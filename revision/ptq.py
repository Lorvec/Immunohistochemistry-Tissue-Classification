"""Common artifact and runtime settings for the paired CPU quantization analyses."""

import hashlib
import platform
from pathlib import Path

MODEL_NAME = 'small_single_KD'
SEEDS = (42, 123, 2026)
PRECISIONS = ('FP32', 'INT8')
THREADS = 8
BENCHMARK = {1: (10, 40), 64: (5, 20)}
PROVIDER = 'CPUExecutionProvider'
INPUT, OUTPUT = 'images', 'logits'


def file_identity(path):
    with path.open('rb') as stream:
        return {'sha256': hashlib.file_digest(stream, 'sha256').hexdigest(),
                'bytes': path.stat().st_size}


def sample_digest(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def model_paths(root, seed):
    folder = root / f'seed_{seed}'
    return {p: folder / f'model_{p.lower()}.onnx' for p in PRECISIONS}


def cpu_details():
    path = Path('/proc/cpuinfo')
    lines = path.read_text(encoding='utf-8').splitlines() if path.is_file() else []
    model = next((line.split(':', 1)[1].strip() for line in lines if line.startswith('model name')),
                 platform.processor())
    flags = next((line.split(':', 1)[1].split() for line in lines if line.startswith('flags')), [])
    return model, [flag for flag in flags if 'vnni' in flag or flag == 'amx_int8']


def session_for(model_path, profile_prefix=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=[PROVIDER])
    if session.get_providers() != [PROVIDER]:
        raise RuntimeError(f'Unexpected execution providers: {session.get_providers()}')
    return session
