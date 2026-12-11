"""Reproduce the ONNX Runtime profiling and PyTorch agreement analyses (S8–S9)."""

import argparse
import gzip
import json
import platform
import random
import shutil
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from revision.ptq import (
    BENCHMARK, INPUT, MODEL_NAME, OUTPUT, PRECISIONS, PROVIDER, SEEDS, THREADS,
    cpu_details, file_identity, model_paths, sample_digest, session_for,
)

AGREEMENT_COUNT = 1024
AGREEMENT_SEED = 4736656
AGREEMENT_ORT_BATCH = 32
PROFILE_REPEATS = 5


def checked_scores(session, images, count):
    scores = session.run([OUTPUT], {INPUT: images})[0]
    if scores.shape != (count, 7) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid ONNX logits with shape {scores.shape}.')
    return scores


def select_patches(dataset, count, sampling_seed):
    import mihic_pipeline as mihic

    split = "test"
    counts = Counter(dataset.targets)
    if list(dataset.classes) != list(mihic.CLASSES) or [counts[i] for i in range(len(dataset.classes))] != mihic.EXPECTED[split]:
        raise ValueError(f'{split} does not match the archived MIHIC class order and counts.')
    groups = defaultdict(list)
    for i, (path, label) in enumerate(dataset.samples):
        groups[mihic.analyze_stain(path), int(label)].append(i)
    if {stain for stain, _ in groups} != set(mihic.STAINS):
        raise ValueError(f'Unexpected stain identifiers in {split}.')
    if not len(groups) <= count <= len(dataset):
        raise ValueError(f'Patch count must be between {len(groups)} and {len(dataset)} for {split}.')
    rng = random.Random(sampling_seed)
    indices = [rng.choice(groups[key]) for key in sorted(groups)]
    used = set(indices)
    indices.extend(rng.sample([i for i in range(len(dataset)) if i not in used], count - len(indices)))
    return sorted(indices)



def summarize_agreement(seed, targets, scores):
    pairs = [('pytorch_cpu_fp32', 'ort_cpu_fp32'), ('ort_cpu_fp32', 'ort_cpu_int8')]
    if 'pytorch_cuda_amp' in scores:
        pairs.extend([('pytorch_cuda_fp32', 'pytorch_cuda_amp'),
                      ('pytorch_cuda_fp32', 'pytorch_cpu_fp32'),
                      ('pytorch_cuda_amp', 'ort_cpu_fp32')])
    for a, b in pairs:
        u, v = scores[a], scores[b]
        if u.shape != v.shape or len(u) != len(targets) or not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError(f'Non-finite or misaligned logits for {a} versus {b}.')
        difference = np.abs(u.astype(np.float64) - v.astype(np.float64))
        u_class, v_class = u.argmax(axis=1), v.argmax(axis=1)
        f1_a = f1_score(targets, u_class, average='macro', zero_division=0)
        f1_b = f1_score(targets, v_class, average='macro', zero_division=0)
        yield {'seed': seed, 'reference': a, 'comparison': b, 'n_patches': len(targets),
               'mean_abs_logit_diff': difference.mean(), 'p95_abs_logit_diff': np.percentile(difference, 95),
               'max_abs_logit_diff': difference.max(),
               'patches_all_logits_close': int(np.isclose(v, u, atol=1e-4, rtol=1e-4).all(axis=1).sum()),
               'top1_disagreements': int(np.count_nonzero(u_class != v_class)),
               'top1_agreement': float(np.mean(u_class == v_class)),
               'subset_macro_f1_reference': f1_a, 'subset_macro_f1_comparison': f1_b,
               'subset_macro_f1_delta': f1_b - f1_a}


def infer_paired(seed, model, sessions, loader, selected):
    import torch

    sources = defaultdict(list)
    labels, order = [], []
    gpu_model = None
    if torch.cuda.is_available():
        from copy import deepcopy
        gpu_model = deepcopy(model).cuda().eval()
    for images, target, indices in loader:
        images = images.contiguous()
        labels.extend(target.tolist())
        order.extend(indices.tolist())
        with torch.inference_mode():
            sources['pytorch_cpu_fp32'].append(model(images).float().numpy())
            if gpu_model is not None:
                gpu_images = images.to('cuda')
                sources['pytorch_cuda_fp32'].append(gpu_model(gpu_images).float().cpu().numpy())
                with torch.autocast('cuda', dtype=torch.float16):
                    amp = gpu_model(gpu_images)
                sources['pytorch_cuda_amp'].append(amp.float().cpu().numpy())
        for precision, session in sessions.items():
            parts = [checked_scores(session, part.numpy(), len(part)) for part in images.split(AGREEMENT_ORT_BATCH)]
            sources[f'ort_cpu_{precision.lower()}'].append(np.concatenate(parts))
    if order != selected:
        raise RuntimeError(f'Sample order mismatch for seed {seed}.')
    targets = np.asarray(labels, dtype=np.int64)
    return targets, {name: np.concatenate(parts) for name, parts in sources.items()}


def operator_groups(args):
    op = args.get('op_name', '')
    if op in {'QuantizeLinear', 'DequantizeLinear', 'DynamicQuantizeLinear'}:
        return 'quantize_dequantize'
    if op.startswith(('QLinear', 'QGemm', 'QOrdered', 'QAttention')) or 'Integer' in op or op == 'DynamicQuantizeMatMul':
        return 'quantized_compute'
    if op in {'Flatten', 'Transpose', 'Reshape', 'Squeeze', 'Unsqueeze', 'Identity', 'Shape', 'Memcpy',
              'Gather', 'Concat', 'Slice', 'Expand', 'Resize', 'Constant', 'ReorderInput', 'ReorderOutput'}:
        return 'layout_or_tensor_ops'
    signatures = [signature for name in ('input_type_shape', 'output_type_shape') for signature in args.get(name, [])]
    if any(str(key).lower() in {'float', 'float32', 'float16', 'bfloat16', 'double', 'float64'}
           for signature in signatures if isinstance(signature, dict) for key in signature):
        return 'floating_point'
    return 'other_or_unclassified'


def parse_trace(events, expected_runs, profile_repeats):
    runs = sorted((float(e['ts']), float(e['ts']) + float(e['dur'])) for e in events
                  if e.get('cat') == 'Session' and e.get('name') == 'model_run' and 'dur' in e)
    if len(runs) != expected_runs:
        raise RuntimeError(f'Expected {expected_runs} profiled ORT runs; found {len(runs)}.')
    starts = [start for start, _ in runs]
    first_timed = expected_runs - profile_repeats
    by_run = defaultdict(list)
    for event in events:
        if event.get('cat') != 'Node' or not event.get('name', '').endswith('_kernel_time'):
            continue
        start = float(event['ts'])
        run = bisect_right(starts, start) - 1
        if run < first_timed or start >= runs[run][1]:
            continue
        duration = float(event['dur'])
        if duration < 0 or start + duration > runs[run][1] + 1:
            raise ValueError('Invalid or overlapping operator timing in ORT trace.')
        args = event.get('args', {})
        by_run[run].append({'operator': args.get('op_name', 'unknown'), 'group': operator_groups(args),
                            'provider': args.get('provider', 'unknown'), 'duration_us': duration})
    if any(not by_run[i] for i in range(first_timed, expected_runs)):
        raise RuntimeError('A post-warm-up ORT run has no kernel events.')
    return [(i - first_timed + 1, (runs[i][1] - runs[i][0]) / 1000, by_run[i])
            for i in range(first_timed, expected_runs)]


def timed_cpu(seed, sessions, feeds):
    measurements = []
    for batch, (warmups, repeats) in BENCHMARK.items():
        for _ in range(warmups):
            for p in PRECISIONS:
                sessions[p].run([OUTPUT], feeds[batch])
        for repeat in range(1, repeats + 1):
            order = PRECISIONS if repeat % 2 else PRECISIONS[::-1]
            for precision in order:
                start = perf_counter()
                sessions[precision].run([OUTPUT], feeds[batch])
                duration_ms = (perf_counter() - start) * 1000
                measurements.append({'seed': seed, 'batch': batch, 'repeat': repeat,
                                     'precision': precision, 'latency_ms': duration_ms})
    return measurements


def profile_cpu(seed, model_paths, feeds, output_folder):
    groups = ('quantized_compute', 'floating_point', 'quantize_dequantize', 'layout_or_tensor_ops', 'other_or_unclassified')
    grouped_rows, operator_rows = [], []
    for batch, (warmups, _) in BENCHMARK.items():
        for precision in PRECISIONS:
            print(f'  ORT profile {precision}, batch {batch}', flush=True)
            prefix = output_folder / f'profile_{precision.lower()}_batch{batch}'
            session = session_for(model_paths[precision], prefix)
            try:
                for _ in range(warmups + PROFILE_REPEATS):
                    session.run([OUTPUT], feeds[batch])
            finally:
                trace = Path(session.end_profiling())
            del session
            data = json.loads(trace.read_text(encoding='utf-8'))
            for repeat, duration, rows in parse_trace(data, warmups + PROFILE_REPEATS, PROFILE_REPEATS):
                fields = {'seed': seed, 'batch': batch, 'precision': precision, 'repeat': repeat}
                operator_counts = Counter((r['group'], r['operator'], r['provider']) for r in rows)
                operator_time = defaultdict(float)
                for row in rows:
                    operator_time[row['group'], row['operator'], row['provider']] += row['duration_us']
                total = sum(operator_time.values())
                if total <= 0:
                    raise RuntimeError('No positive operator durations in the selected ORT call.')
                for key, microseconds in operator_time.items():
                    group, operator, provider = key
                    operator_rows.append({**fields, 'group': group, 'operator': operator, 'provider': provider,
                                          'kernel_count': operator_counts[key], 'operator_time_ms': microseconds / 1000})
                for group in groups:
                    microseconds = sum(value for key, value in operator_time.items() if key[0] == group)
                    grouped_rows.append({**fields, 'group': group, 'operator_time_ms': microseconds / 1000,
                                         'pct_of_node_time': 100 * microseconds / total,
                                         'total_node_time_ms': total / 1000, 'profiled_model_run_ms': duration})
            with trace.open('rb') as src, gzip.open(trace.with_suffix('.json.gz'), 'wb', compresslevel=5) as dst:
                shutil.copyfileobj(src, dst)
            trace.unlink()
    return grouped_rows, operator_rows




def compare_full_test(run_root, ptq_root):
    torch_test = pd.read_csv(run_root / 'test_by_seed.csv')
    torch_test = torch_test.query('model == @MODEL_NAME').set_index('seed', verify_integrity=True).macro_f1
    ort_test = pd.read_csv(ptq_root / 'ptq_by_seed.csv')
    ort_test = ort_test.query('precision == "FP32"').set_index('seed', verify_integrity=True).macro_f1
    if set(torch_test.index) != set(SEEDS) or set(ort_test.index) != set(SEEDS):
        raise ValueError('Full-test comparison requires FP32 results for the same three seeds')
    return pd.DataFrame({'pytorch_full_test_macro_f1': torch_test, 'ort_fp32_full_test_macro_f1': ort_test,
                         'ort_minus_pytorch': ort_test - torch_test})


def plot_operator_times(data, out):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    titles = {'quantized_compute': 'Quantized compute', 'floating_point': 'Floating-point operators',
              'quantize_dequantize': 'Quantize/dequantize', 'layout_or_tensor_ops': 'Layout/tensor',
              'other_or_unclassified': 'Other'}
    colors = ['#176b83', '#5a6598', '#bd683c', '#9db7c0', '#cacdd2']
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4), layout='constrained')
    for ax, batch in zip(axes, BENCHMARK, strict=True):
        groups = data.loc[data.batch == batch].groupby(['precision', 'group']).operator_time_ms.mean()
        baseline = np.zeros(len(PRECISIONS))
        for (group, title), color in zip(titles.items(), colors, strict=True):
            values = [groups[precision, group] for precision in PRECISIONS]
            ax.bar(PRECISIONS, values, bottom=baseline, color=color, label=title)
            baseline += values
        ax.set(title=f'Batch {batch}', ylabel='Recorded operator time (ms)')
    axes[1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1, 1))
    fig.savefig(out / 'Figure_S3_ORT_operator_times.png', dpi=300)
    plt.close(fig)


def run(data_root, run_root, ptq_root, output_root):
    import onnx
    import onnxruntime as ort
    import torch
    from torchvision import transforms, __version__ as torchvision_version
    import mihic_pipeline as mihic

    full_test = compare_full_test(run_root, ptq_root)
    artifacts = {}
    for seed in SEEDS:
        checkpoint = run_root / 'runs' / MODEL_NAME / f'seed_{seed}' / 'best.pt'
        metadata = json.loads((ptq_root / f'seed_{seed}' / 'ptq_protocol.json').read_text())
        identity = file_identity(checkpoint)
        if (metadata['model'], metadata['seed'], metadata['checkpoint_sha256']) != (
                MODEL_NAME, seed, identity['sha256']):
            raise ValueError(f'ONNX export is not associated with this checkpoint: {checkpoint}')
        if (metadata['calibration_split'], metadata['calibration_seed'], metadata['calibration_count'],
                metadata['opset']) != ('train', 42, 1000, 17):
            raise ValueError(f'Unexpected PTQ protocol for seed {seed}')
        paths = model_paths(ptq_root, seed)
        artifacts[seed] = (checkpoint, paths, {
            'checkpoint_sha256': identity['sha256'], 'checkpoint_epoch': metadata['checkpoint_epoch'],
            'onnx': {p: file_identity(path) for p, path in paths.items()},
        })

    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError(f'{PROVIDER} is unavailable')
    torch.set_num_threads(THREADS)
    cuda = torch.cuda.is_available()
    if cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(),
                                    transforms.Normalize(mihic.MEAN, mihic.STD)])
    test = mihic.IDFolder(data_root / 'test', transform=transform)
    selected = select_patches(test, AGREEMENT_COUNT, AGREEMENT_SEED)
    ids = [Path(test.samples[i][0]).relative_to(data_root).as_posix() for i in selected]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(test, selected),
                                         batch_size=128, shuffle=False, num_workers=0)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = output_root / f'ort_profile_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    cpu, flags = cpu_details()
    mihic.jwrite(out / 'review_protocol.json', {
        'cpu': cpu, 'cpu_reported_int8_related_flags': flags,
        'gpu': torch.cuda.get_device_name(0) if cuda else None,
        'platform': platform.platform(), 'python': platform.python_version(),
        'pytorch': str(torch.__version__), 'torchvision': str(torchvision_version),
        'onnx': onnx.__version__, 'onnxruntime': ort.__version__,
        'provider': PROVIDER, 'intra_op_threads': THREADS, 'inter_op_threads': 1,
        'ort_execution_mode': 'ORT_SEQUENTIAL', 'ort_graph_optimization': 'ORT_ENABLE_ALL',
        'pytorch_cuda_tf32': False if cuda else None, 'pytorch_cuda_amp_dtype': 'float16' if cuda else None,
        'agreement_split': 'test', 'agreement_count': len(selected), 'agreement_seed': AGREEMENT_SEED,
        'agreement_sampling': 'one per observed stain/class stratum; remainder sampled without replacement',
        'agreement_ids_sha256': sample_digest(ids), 'agreement_pytorch_batch': 128,
        'agreement_ort_batch': AGREEMENT_ORT_BATCH, 'agreement_atol': 1e-4, 'agreement_rtol': 1e-4,
        'synthetic_input_seed': 42, 'benchmark_warmups_and_repeats': BENCHMARK,
        'profiling_repeats_per_configuration': PROFILE_REPEATS,
        'node_time_note': 'Shares use sums of operator events. Unprofiled wall time is reported separately.',
        'seeds': SEEDS,
    })
    pd.DataFrame({'sample_id': ids, 'stain': [mihic.analyze_stain(test.samples[i][0]) for i in selected],
                  'target_class': [test.classes[test.targets[i]] for i in selected]}).to_csv(
        out / 'agreement_test_sample.csv', index=False)
    full_test.to_csv(out / 'full_test_table3_vs_table6.csv')
    rng = np.random.default_rng(42)
    feeds = {batch: {INPUT: rng.standard_normal((batch, 3, 128, 128), dtype=np.float32)} for batch in BENCHMARK}
    for seed, (checkpoint, paths, manifest) in artifacts.items():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (state['model'], state['seed'], state['epoch'], list(state['classes'])) != (
                MODEL_NAME, seed, manifest['checkpoint_epoch'], list(mihic.CLASSES)):
            raise ValueError(f'Checkpoint metadata mismatch: {checkpoint}')
        model, _ = mihic.make_model(MODEL_NAME, pretrained=False)
        model.load_state_dict(state['state_dict'], strict=True)
        model.float().eval()
        seed_out = out / f'seed_{seed}'
        seed_out.mkdir()
        mihic.jwrite(seed_out / 'model_identity.json', manifest)
        sessions = {p: session_for(path) for p, path in paths.items()}
        print(f'Seed {seed}: agreement and unprofiled timing', flush=True)
        targets, scores = infer_paired(seed, model, sessions, loader, selected)
        pd.DataFrame(summarize_agreement(seed, targets, scores)).to_csv(seed_out / 'agreement_by_seed.csv', index=False)
        pd.DataFrame(timed_cpu(seed, sessions, feeds)).to_csv(seed_out / 'timings.csv', index=False)
        del sessions, model
        group, operators = profile_cpu(seed, paths, feeds, seed_out)
        pd.DataFrame(group).to_csv(seed_out / 'profile_groups.csv', index=False)
        pd.DataFrame(operators).to_csv(seed_out / 'operator_breakdown.csv', index=False)

    for name in ('agreement_by_seed', 'timings', 'profile_groups', 'operator_breakdown'):
        frame = pd.concat([pd.read_csv(out / f'seed_{seed}' / f'{name}.csv') for seed in SEEDS], ignore_index=True)
        frame.to_csv(out / f'{name}.csv', index=False)
    timing = pd.read_csv(out / 'timings.csv').groupby(['seed', 'batch', 'precision'], as_index=False)['latency_ms'].median()
    timing = timing.rename(columns={'latency_ms': 'median_latency_ms'})
    timing['images_per_s'] = 1000 * timing['batch'] / timing['median_latency_ms']
    timing.to_csv(out / 'benchmark_by_seed.csv', index=False)
    wide = timing.pivot(index=['seed', 'batch'], columns='precision', values='median_latency_ms').reset_index()
    wide['int8_over_fp32_latency_ratio'] = wide['INT8'] / wide['FP32']
    wide.to_csv(out / 'paired_wall_time.csv', index=False)
    timing.groupby(['batch', 'precision'])[['median_latency_ms', 'images_per_s']].agg(['mean', 'std']).to_csv(out / 'benchmark_mean_sd.csv')
    prof_by_seed = pd.read_csv(out / 'profile_groups.csv').groupby(['seed', 'batch', 'precision', 'group'], as_index=False)[['operator_time_ms', 'pct_of_node_time']].mean()
    prof_by_seed.to_csv(out / 'profile_groups_by_seed.csv', index=False)
    prof_by_seed.groupby(['batch', 'precision', 'group'])[['operator_time_ms', 'pct_of_node_time']].agg(['mean', 'std']).to_csv(out / 'profile_groups_mean_sd.csv')

    plot_operator_times(prof_by_seed, out)
    print(f'ORT profiling results: {out}', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--ptq-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root.expanduser().resolve(), args.run_root.expanduser().resolve(),
        args.ptq_root.expanduser().resolve(), args.output_root.expanduser().resolve())


if __name__ == '__main__':
    main()
