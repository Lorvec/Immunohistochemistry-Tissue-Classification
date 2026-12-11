"""Reproduce the matched ONNX Runtime and OpenVINO CPU comparison (Table S12)."""

import argparse
import gc
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score

from revision.ptq import (
    BENCHMARK, INPUT, OUTPUT, PRECISIONS, PROVIDER, SEEDS, THREADS,
    cpu_details, file_identity, model_paths, sample_digest, session_for,
)

BACKENDS = ('ONNX Runtime CPU', 'OpenVINO CPU')
AGREEMENT_BATCH = 32


def check_models(ptq_root, profile_root):
    paths, identities = {}, {}
    for seed in SEEDS:
        path = profile_root / f'seed_{seed}' / 'model_identity.json'
        reference = json.loads(path.read_text(encoding='utf-8'))['onnx']
        for precision, model in model_paths(ptq_root, seed).items():
            actual = file_identity(model)
            if any(actual[key] != reference[precision][key] for key in actual):
                raise ValueError(f'ONNX file does not match the ORT profiling run: {model}')
            paths[seed, precision] = model
            identities[f'{seed}/{precision}'] = actual
    return paths, identities


def load_agreement_data(data_root, profile_root):
    from torchvision import transforms
    from mihic_pipeline import CLASSES, MEAN, STD

    sample_path = profile_root / 'agreement_test_sample.csv'
    manifest = pd.read_csv(sample_path, dtype=str)
    ids = manifest.sample_id.tolist()
    protocol = json.loads((profile_root / 'review_protocol.json').read_text(encoding='utf-8'))
    if len(ids) != 1024 or len(set(ids)) != 1024:
        raise ValueError('The agreement sample must contain 1,024 unique test patches.')
    if sample_digest(ids) != protocol['agreement_ids_sha256']:
        raise ValueError('The diagnostic sample differs from the ORT profiling run.')
    transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(),
                                    transforms.Normalize(MEAN, STD)])
    images = np.empty((len(ids), 3, 128, 128), dtype=np.float32)
    targets = np.empty(len(ids), dtype=np.int64)
    for i, row in enumerate(manifest.itertuples(index=False)):
        relative = Path(row.sample_id)
        if relative.is_absolute() or '..' in relative.parts or relative.parts[:2] != ('test', row.target_class):
            raise ValueError(f'Unexpected test ID and class combination: {row.sample_id}')
        with Image.open(data_root / relative) as image:
            images[i] = transform(image.convert('RGB')).numpy()
        targets[i] = CLASSES.index(row.target_class)
    return sample_path.read_bytes(), images, targets


def ort_runner(path):
    session = session_for(path)

    def predict(images):
        return session.run([OUTPUT], {INPUT: images})[0]

    return predict


def compile_cpu(core, path, profiling=False):
    import openvino as ov
    import openvino.properties as ov_props
    import openvino.properties.hint as ov_hints
    import openvino.properties.streams as ov_streams

    config = {ov_props.inference_num_threads: THREADS,
              ov_streams.num: 1,
              ov_hints.performance_mode: ov_hints.PerformanceMode.LATENCY,
              ov_hints.inference_precision: ov.Type.f32,
              ov_hints.enable_cpu_pinning: False,
              ov_props.enable_profiling: profiling}
    model = core.read_model(str(path))
    return core.compile_model(model, 'CPU', config), config


def ov_runner(core, path, profiling=False):
    compiled, config = compile_cpu(core, path, profiling=profiling)
    request = compiled.create_infer_request()
    def predict(images):
        return request.infer({0: images}, share_inputs=True, share_outputs=False)[compiled.output(0)]
    return predict, compiled, request, config


def check_scores(scores, n):
    scores = np.asarray(scores)
    if scores.shape != (n, 7) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid logits of shape {scores.shape}.')
    return scores


def time_unprofiled(predict, inputs, seed, backend, precision, block):
    rows = []
    for batch, (warmups, repeats) in BENCHMARK.items():
        images = inputs[batch]
        for _ in range(warmups):
            predict(images)
        for repeat in range(1, repeats + 1):
            start = perf_counter()
            predict(images)
            elapsed = (perf_counter() - start) * 1000
            rows.append({'seed': seed, 'backend': backend, 'precision': precision, 'block': block,
                         'batch': batch, 'repeat': repeat, 'latency_ms': elapsed})
    return rows


def evaluate_subset(predict, images):
    chunks = [images[i:i + AGREEMENT_BATCH] for i in range(0, len(images), AGREEMENT_BATCH)]
    return np.concatenate([check_scores(predict(chunk), len(chunk)).copy() for chunk in chunks])


def comparison_rows(scores, targets, seed):
    pairs = [((backend, 'FP32'), (backend, 'INT8')) for backend in BACKENDS]
    pairs += [((BACKENDS[0], precision), (BACKENDS[1], precision)) for precision in PRECISIONS]
    rows = []
    for left, right in pairs:
        if left not in scores or right not in scores:
            continue
        a, b = scores[left], scores[right]
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        y_a, y_b = a.argmax(axis=1), b.argmax(axis=1)
        disagreements = int(np.count_nonzero(y_a != y_b))
        f1a = f1_score(targets, y_a, average='macro', zero_division=0)
        f1b = f1_score(targets, y_b, average='macro', zero_division=0)
        rows.append({'seed': seed, 'reference_backend': left[0], 'reference_precision': left[1],
                     'comparison_backend': right[0], 'comparison_precision': right[1], 'n_patches': len(targets),
                     'top1_disagreements': disagreements, 'top1_agreement': 1 - disagreements / len(targets),
                     'mean_abs_logit_difference': float(d.mean()), 'max_abs_logit_difference': float(d.max()),
                     'reference_subset_macro_f1': f1a, 'comparison_subset_macro_f1': f1b,
                     'subset_macro_f1_delta': f1b-f1a})
    return rows


def as_text(value):
    try:
        value = value.value
    except (AttributeError, RuntimeError, TypeError):
        pass
    return str(value)


def compiled_nodes(compiled, seed, precision):
    rows = []
    for node in compiled.get_runtime_model().get_ordered_ops():
        info = node.get_rt_info()
        fields = {}
        for key in ('runtimePrecision', 'execType', 'layerType', 'originalLayersNames'):
            try:
                fields[key] = as_text(info[key]) if key in info else ''
            except (KeyError, RuntimeError, TypeError):
                fields[key] = ''
        rows.append({'seed': seed, 'precision': precision, 'node': node.get_friendly_name(),
                     'node_type': node.get_type_name(), **fields})
    return rows


def ov_profiles(core, path, inputs, seed, precision):
    predict, compiled, request, _ = ov_runner(core, path, profiling=True)
    rows = []
    for batch, (warmups, _) in BENCHMARK.items():
        for _ in range(warmups):
            predict(inputs[batch])
        check_scores(predict(inputs[batch]), batch)
        for item in request.get_profiling_info():
            rows.append({'seed': seed, 'precision': precision, 'batch': batch,
                         'node_name': item.node_name, 'node_type': item.node_type,
                         'execution_type': item.exec_type, 'status': str(item.status),
                         'real_time_us': item.real_time.total_seconds() * 1e6,
                         'cpu_time_us': item.cpu_time.total_seconds() * 1e6})
    nodes = compiled_nodes(compiled, seed, precision)
    return rows, nodes


def summarize_timing(raw):
    per_seed = raw.groupby(['seed', 'backend', 'precision', 'batch'], as_index=False).agg(
        median_latency_ms=('latency_ms', 'median'), n_timed_calls=('latency_ms', 'size'), n_blocks=('block', 'nunique'))
    per_seed['images_per_s'] = 1000 * per_seed['batch'] / per_seed['median_latency_ms']
    paired = per_seed.pivot(index=['seed', 'backend', 'batch'], columns='precision', values='median_latency_ms')
    paired = paired.reindex(columns=list(PRECISIONS)).dropna().reset_index()
    paired['INT8_latency_divided_by_FP32'] = paired.INT8 / paired.FP32
    cross = per_seed.pivot(index=['seed', 'precision', 'batch'], columns='backend', values='median_latency_ms')
    cross = cross.reindex(columns=list(BACKENDS)).dropna().reset_index()
    cross['OpenVINO_latency_divided_by_ORT'] = cross['OpenVINO CPU'] / cross['ONNX Runtime CPU']
    return per_seed, paired, cross


def run(data_root, ptq_root, profile_root, output_root):
    import onnxruntime as ort
    import openvino as ov

    paths, identities = check_models(ptq_root, profile_root)
    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError('ONNX Runtime CPUExecutionProvider is unavailable.')
    core = ov.Core()
    if 'CPU' not in core.available_devices:
        raise RuntimeError(f'OpenVINO CPU plugin is unavailable: {core.available_devices}')
    cpu, flags = cpu_details()
    print(f'CPU: {cpu}\nOpenVINO: {ov.__version__}\nONNX Runtime: {ort.__version__}', flush=True)
    if '265K' not in cpu:
        print('This CPU differs from the original Core Ultra 7 265K. Use the concurrent comparison as a new hardware result.', flush=True)
    sample_csv, images, targets = load_agreement_data(data_root, profile_root)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = output_root / f'openvino_benchmark_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'agreement_test_sample.csv').write_bytes(sample_csv)
    (out / 'protocol.json').write_text(json.dumps({
        'cpu': cpu, 'cpu_reported_int8_related_flags': flags, 'platform': platform.platform(),
        'python': platform.python_version(), 'numpy': np.__version__, 'onnxruntime': ort.__version__,
        'openvino': ov.__version__, 'model_identity': identities,
        'model_root': str(ptq_root), 'thread_limit': THREADS, 'ort_inter_op_threads': 1,
        'ort_execution_mode': 'ORT_SEQUENTIAL', 'ort_graph_optimization': 'ORT_ENABLE_ALL',
        'ov_inference_device': 'CPU', 'ov_streams': 1, 'ov_performance_hint': 'LATENCY',
        'ov_floating_point_precision_hint': 'f32', 'ov_cpu_pinning': False,
        'timing': 'One synchronous request per runtime; dynamic batch ONNX exports. '
                  'Each timing block compiles or loads only one backend/model at a time. '
                  'Compilation, profiling and data preparation are outside wall-clock timing. '
                  'Each block times batch 1 and batch 64 after shape-specific warm-up. '
                  'The four conditions are rotated by seed and reversed in the second block. Agreement follows timing.',
        'timed_blocks': 2, 'warmups_and_repeats_per_block': BENCHMARK,
        'synthetic_input_seed': 42, 'agreement_sample_sha256': json.loads((profile_root / 'review_protocol.json').read_text())['agreement_ids_sha256'],
        'agreement_patch_count': len(targets), 'agreement_split': 'test', 'agreement_batch_size': AGREEMENT_BATCH,
        'profiling': 'Separate OpenVINO profiled sessions. Executed operation labels are reported as exposed by the CPU plugin.',
    }, indent=2) + '\n', encoding='utf-8')
    print(f'Output: {out}', flush=True)
    rng = np.random.default_rng(42)
    inputs = {batch: rng.standard_normal((batch, 3, 128, 128), dtype=np.float32) for batch in BENCHMARK}
    conditions = [(backend, precision) for backend in BACKENDS for precision in PRECISIONS]
    timings, checks, failures, profiles, runtime_graph = [], [], [], [], []
    for i, seed in enumerate(SEEDS):
        print(f'\nSeed {seed}', flush=True)
        subset = {}
        order = conditions[i:] + conditions[:i]
        for block, ordering in [(1, order), (2, order[::-1])]:
            for backend, precision in ordering:
                path = paths[seed, precision]
                predict = compiled = request = None
                print(f'  Block {block}: {backend} | {precision}', flush=True)
                try:
                    if backend == BACKENDS[0]:
                        predict = ort_runner(path)
                    else:
                        predict, compiled, request, _ = ov_runner(core, path)
                    for batch in BENCHMARK:
                        check_scores(predict(inputs[batch]), batch)
                    timings += time_unprofiled(predict, inputs, seed, backend, precision, block)
                except (RuntimeError, ValueError, TypeError) as exc:
                    failures.append({'seed': seed, 'backend': backend, 'precision': precision,
                                     'stage': 'timing', 'block': block, 'error': str(exc)})
                    print(f'    Timing failed: {exc}', flush=True)
                finally:
                    predict = compiled = request = None
                    gc.collect()
        completed = {(row['backend'], row['precision']) for row in timings if row['seed'] == seed}
        for backend, precision in conditions:
            if (backend, precision) not in completed:
                continue
            predict = compiled = request = None
            print(f'  Agreement on 1,024 patches: {backend} | {precision}', flush=True)
            try:
                if backend == BACKENDS[0]:
                    predict = ort_runner(paths[seed, precision])
                else:
                    predict, compiled, request, _ = ov_runner(core, paths[seed, precision])
                subset[backend, precision] = evaluate_subset(predict, images)
            except (RuntimeError, ValueError, TypeError) as exc:
                failures.append({'seed': seed, 'backend': backend, 'precision': precision,
                                 'stage': 'test_subset', 'block': None, 'error': str(exc)})
                print(f'    Subset check failed: {exc}', flush=True)
            finally:
                predict = compiled = request = None
                gc.collect()
        checks += comparison_rows(subset, targets, seed)
        subset_keys = {f'{"ort" if b == BACKENDS[0] else "ov"}_{p.lower()}': logits for (b, p), logits in subset.items()}
        np.savez_compressed(out / f'seed_{seed}_subset_logits.npz', reference=targets, **subset_keys)
        for precision in PRECISIONS:
            if (BACKENDS[1], precision) not in completed:
                continue
            try:
                print(f'  Inspecting OpenVINO {precision} operation precision', flush=True)
                executed, nodes = ov_profiles(core, paths[seed, precision], inputs, seed, precision)
                profiles += executed
                runtime_graph += nodes
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                failures.append({'seed': seed, 'backend': BACKENDS[1], 'precision': precision,
                                 'stage': 'profiling', 'block': None, 'error': str(exc)})
                print(f'    Profiling failed: {exc}', flush=True)
        pd.DataFrame(timings).to_csv(out / 'timed_calls.csv', index=False)
        pd.DataFrame(checks).to_csv(out / 'subset_agreement.csv', index=False)
        print(f'Seed {seed} complete', flush=True)
    pd.DataFrame(failures, columns=['seed', 'backend', 'precision', 'stage', 'block', 'error']).to_csv(out / 'run_failures.csv', index=False)
    pd.DataFrame(profiles, columns=['seed', 'precision', 'batch', 'node_name', 'node_type', 'execution_type',
                                    'status', 'real_time_us', 'cpu_time_us']).to_csv(out / 'openvino_executed_operations.csv', index=False)
    graph = pd.DataFrame(runtime_graph, columns=['seed', 'precision', 'node', 'node_type', 'runtimePrecision',
                                                 'execType', 'layerType', 'originalLayersNames'])
    graph.to_csv(out / 'openvino_runtime_graph.csv', index=False)
    if len(graph):
        graph.groupby(['seed', 'precision', 'runtimePrecision', 'execType'], dropna=False).size().rename('node_count').reset_index().to_csv(
            out / 'openvino_runtime_precision_summary.csv', index=False)
    if timings:
        per_seed, ratios, cross = summarize_timing(pd.DataFrame(timings))
        per_seed.to_csv(out / 'benchmark_by_seed.csv', index=False)
        ratios.to_csv(out / 'int8_vs_fp32_by_seed.csv', index=False)
        cross.to_csv(out / 'openvino_vs_ort_by_seed.csv', index=False)
        rows = []
        for (backend, batch), frame in ratios.groupby(['backend', 'batch']):
            usable = frame.INT8_latency_divided_by_FP32
            rows.append({'backend': backend, 'batch': batch, 'n_paired_seeds': len(frame),
                         'int8_over_fp32_mean': usable.mean(), 'int8_over_fp32_sd': usable.std()})
        ratios_summary = pd.DataFrame(rows)
        per_seed.groupby(['backend','precision','batch'])[['median_latency_ms','images_per_s']].agg(['mean','std']).to_csv(
            out / 'benchmark_mean_sd.csv')
        ratios_summary.to_csv(out / 'int8_vs_fp32_summary.csv', index=False)
    expected_rows = len(SEEDS) * len(conditions) * 2 * sum(reps for _, reps in BENCHMARK.values())
    if len(timings) != expected_rows or len(checks) != 4 * len(SEEDS) or failures:
        raise RuntimeError(f'Some benchmark conditions did not complete. See {out / 'run_failures.csv'}.')
    print(f'OpenVINO comparison results: {out}', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--ptq-root', type=Path, required=True)
    parser.add_argument('--profile-root', type=Path, required=True, help='Timestamped output from revision.ort_profile.')
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root.expanduser().resolve(), args.ptq_root.expanduser().resolve(),
        args.profile_root.expanduser().resolve(), args.output_root.expanduser().resolve())


if __name__ == '__main__':
    main()
