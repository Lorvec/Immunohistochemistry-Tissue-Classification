"""Generate the revision's tables and figures from completed MIHIC runs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = (42, 123, 2026)
METRICS = ['macro_f1', 'accuracy', 'balanced_accuracy', 'auroc', 'nll', 'ece15', 'brier']
SIZES = ('nano', 'tiny', 'small')
SCALES = ('single', 'multi')
OBJECTIVES = ('noKD', 'KD')
ORIGINAL = ('teacher', 'repvit', 'mobilenetv4', 'shvit', 'efficientnetb0', 'mobilenetv3', 'tinycnn',
            *(f'{size}_{scale}_{kd}' for size in SIZES for scale in SCALES for kd in OBJECTIVES))
PRETRAINED_PAIRS = (('efficientnetb0_imagenet', 'efficientnetb0'),
                    ('mobilenetv3_small_imagenet', 'mobilenetv3'))
CLASS_MODELS = ('teacher', 'small_single_KD')
CLASSES = ('Immune cells', 'Necrosis', 'Other', 'Stroma', 'Tumor', 'alveoli', 'background')
TEST_SUPPORT = np.array([2393, 7694, 12937, 7592, 27993, 2891, 3937])


def read_runs(root, filename, models):
    path = root / filename
    data = pd.read_csv(path).set_index(['model', 'seed'], verify_integrity=True)
    expected = pd.MultiIndex.from_product([models, SEEDS], names=['model', 'seed'])
    if len(data) != len(expected) or not data.index.isin(expected).all():
        raise ValueError(f'Unexpected model/seed coverage in {path}')
    return data.reindex(expected)


def summarize(test):
    result = test[METRICS].groupby(level='model', sort=False).agg(['mean', 'std'])
    result.columns = [f'{metric}_{stat}' for metric, stat in result.columns]
    return result


def paired_differences(test, pairs):
    rows = []
    for first, second in pairs:
        delta = test.loc[first, METRICS] - test.loc[second, METRICS]
        rows.append(delta.rename(columns=lambda metric: f'delta_{metric}').assign(
            first=first, second=second).set_index(['first', 'second'], append=True)
            .reorder_levels(['first', 'second', 'seed']))
    return pd.concat(rows)


def write_training_tables(run_root, pretrained_root, out):
    pretrained = tuple(model for model, _ in PRETRAINED_PAIRS)
    original_test = read_runs(run_root, 'test_by_seed.csv', ORIGINAL)[METRICS]
    pretrained_test = read_runs(pretrained_root, 'test_by_seed.csv', pretrained)[METRICS]
    test = pd.concat([original_test, pretrained_test])
    validation = pd.concat([
        read_runs(run_root, 'validation_by_seed.csv', ORIGINAL),
        read_runs(pretrained_root, 'validation_by_seed.csv', pretrained),
    ])
    if not np.isfinite(test.to_numpy()).all():
        raise ValueError('The test metrics contain non-finite values')
    params = validation.parameters.groupby(level='model').first()
    if not validation.parameters.groupby(level='model').nunique().eq(1).all():
        raise ValueError('Parameter counts vary across seeds for a configuration')
    original_test.to_csv(out / 'S1_test_metrics_by_seed.csv')
    summarize(original_test).join(params).to_csv(out / 'S2_test_metrics_mean_sd.csv')
    kd = [(f'{size}_{scale}_KD', f'{size}_{scale}_noKD') for size in SIZES for scale in SCALES]
    kernels = [(f'{size}_multi_{kd}', f'{size}_single_{kd}') for size in SIZES for kd in OBJECTIVES]
    paired_differences(test, kd).to_csv(out / 'S3_paired_KD_minus_noKD.csv')
    paired_differences(test, kernels).to_csv(out / 'S4_paired_mixed_minus_single.csv')
    pretrained_test.to_csv(out / 'S5_pretrained_by_seed.csv')
    summarize(pretrained_test).join(params).to_csv(out / 'S5_pretrained_mean_sd.csv')
    paired_differences(test, PRETRAINED_PAIRS).to_csv(out / 'S5_paired_pretrained_minus_scratch.csv')
    validation[['epochs_run', 'best_epoch']].to_csv(out / 'S6_epochs.csv')

    efficiency = pd.read_csv(run_root / 'efficiency.csv').set_index('model', verify_integrity=True)
    if set(efficiency.index) != set(ORIGINAL) or not efficiency.seed.eq(42).all():
        raise ValueError('Table S7 requires the 19 original seed-42 model benchmarks')
    efficiency = efficiency.join(summarize(original_test)[['macro_f1_mean', 'macro_f1_std']])
    efficiency.to_csv(out / 'S7_measured_inference.csv')
    plot_efficiency(efficiency, out)


def plot_efficiency(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True, layout='constrained')
    metrics = [('CPU_batch1_ms', 'CPU batch-1 latency (ms)'),
               ('GPU_batch1_ms', 'GPU batch-1 latency (ms)'),
               ('GPU_batch64_img_per_s', 'GPU batch-64 throughput (images/s)')]
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        if not np.isfinite(rows[metric]).all() or (rows[metric] <= 0).any():
            raise ValueError(f'Missing measured values for {metric}')
        for model, row in rows.iterrows():
            marked = model in CLASS_MODELS
            color = '#765089' if model == 'teacher' else '#156783' if model in ORIGINAL[7:] else '#6b7279'
            ax.errorbar(row[metric], row.macro_f1_mean, yerr=row.macro_f1_std, fmt='o', ms=5 if marked else 3,
                        color=color, alpha=1 if marked else .65)
            if marked:
                label_text = 'Teacher' if model == 'teacher' else 'Small single + KD'
                ax.annotate(label_text, (row[metric], row.macro_f1_mean), xytext=(3, 4),
                            textcoords='offset points', fontsize=7)
        ax.set(xscale='log', xlabel=label)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Test Macro-F1')
    fig.savefig(out / 'Figure_S2_latency_throughput.png', dpi=300)
    plt.close(fig)


def plot_histories(run_root, pretrained_root, out):
    originals = ('teacher', 'nano_single_KD', 'nano_single_noKD', 'small_single_KD', 'small_single_noKD')
    def history(root, model):
        return pd.read_csv(root / 'runs' / model / 'seed_42' / 'history.csv')

    pretrained_validation = pd.read_csv(pretrained_root / 'validation_by_seed.csv').set_index(['model', 'seed'])
    fig = plt.figure(figsize=(10, 5), layout='constrained')
    left, right = fig.subfigures(1, 2, width_ratios=[1.25, 1])
    ax = left.subplots()
    for model in originals:
        data = history(run_root, model)
        ax.plot(data.epoch, data.macro_f1, label=model)
    ax.set(title='A  Original configurations', xlabel='Epoch', ylabel='Validation Macro-F1')
    ax.legend(fontsize=8, loc='lower right')
    for axis, (model, _) in zip(right.subplots(2, 1, sharex=True), PRETRAINED_PAIRS, strict=True):
        data = history(pretrained_root, model)
        best = int(pretrained_validation.loc[(model, 42), 'best_epoch'])
        axis.plot(data.epoch, data.train_f1_online, '--', label='Training (online)')
        axis.plot(data.epoch, data.macro_f1, label='Validation')
        axis.scatter(best, data.set_index('epoch').loc[best, 'macro_f1'], label='Selected checkpoint')
        axis.set(title=model, ylabel='Macro-F1')
        axis.legend(fontsize=7)
    right.suptitle('B  ImageNet-pretrained baselines', fontsize=11)
    right.axes[-1].set_xlabel('Epoch')
    fig.savefig(out / 'Figure_S1_learning_curves.png', dpi=300)
    plt.close(fig)


def read_matrices(root):
    matrices = {}
    reference = None
    tests = pd.read_csv(root / 'test_by_seed.csv').set_index(['model', 'seed'], verify_integrity=True)
    folders = {(model, seed): root / 'test_results' / model / f'seed_{seed}'
               for model in CLASS_MODELS for seed in SEEDS}
    predictions = {key: folder / 'predictions.csv.gz' for key, folder in folders.items()}
    if all(path.is_file() for path in predictions.values()):
        source = 'matched saved predictions'
        for key, path in predictions.items():
            data = pd.read_csv(path, usecols=['sample_id', 'target', 'prediction'])
            if data.sample_id.isna().any() or not data[['target', 'prediction']].isin(range(len(CLASSES))).all().all():
                raise ValueError(f'Invalid IDs or class labels in {path}')
            data = data.set_index('sample_id', verify_integrity=True).sort_index()
            if reference is None:
                reference = data.target
            elif not reference.equals(data.target):
                raise ValueError(f'Sample IDs or reference labels differ in {path}')
            matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
            np.add.at(matrix, (data.target.to_numpy(dtype=int), data.prediction.to_numpy(dtype=int)), 1)
            matrices[key] = matrix
    else:
        source = 'saved confusion counts; sample-level agreement not checked'
        for key, folder in folders.items():
            path = folder / 'confusion_counts.csv'
            values = pd.read_csv(path, index_col=0).loc[list(CLASSES), list(CLASSES)].to_numpy()
            if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
                raise ValueError(f'Invalid counts in {path}')
            matrices[key] = values.astype(int)
    for key, matrix in matrices.items():
        diag = matrix.diagonal()
        macro = (2 * diag / (matrix.sum(axis=0) + TEST_SUPPORT)).mean()
        if (not np.array_equal(matrix.sum(axis=1), TEST_SUPPORT)
                or not np.isclose(diag.sum() / matrix.sum(), tests.loc[key, 'accuracy'], atol=1e-12, rtol=0)
                or not np.isclose(macro, tests.loc[key, 'macro_f1'], atol=1e-12, rtol=0)):
            raise ValueError(f'Confusion matrix does not match test totals or metrics: {key}')
    return matrices, source


def write_class_reports(run_root, out):
    matrices, source = read_matrices(run_root)
    metrics, confusions = [], []
    for (model, seed), matrix in matrices.items():
        diag = matrix.diagonal()
        predicted = matrix.sum(0)
        precision = np.divide(diag, predicted, out=np.zeros(len(CLASSES)), where=predicted > 0)
        for i, label in enumerate(CLASSES):
            metrics.append({'model': model, 'seed': seed, 'class': label, 'support': TEST_SUPPORT[i],
                            'correct': diag[i], 'incorrect': TEST_SUPPORT[i] - diag[i],
                            'precision': precision[i], 'recall': diag[i] / TEST_SUPPORT[i],
                            'f1': 2 * diag[i] / (predicted[i] + TEST_SUPPORT[i])})
        for i, actual in enumerate(CLASSES):
            for j, predicted_label in enumerate(CLASSES):
                confusions.append({'model': model, 'seed': seed, 'reference_class': actual,
                                   'predicted_class': predicted_label, 'count': matrix[i, j],
                                   'row_percent': 100 * matrix[i, j] / TEST_SUPPORT[i]})
    data = pd.DataFrame(metrics)
    data.to_csv(out / 'S10_class_metrics_by_seed.csv', index=False)
    data.groupby(['model', 'class'], sort=False)[['precision', 'recall', 'f1']].agg(['mean', 'std']).to_csv(
        out / 'S10_class_metrics_mean_sd.csv')
    totals = data.groupby(['model', 'seed'], sort=False)[['correct', 'incorrect']].sum()
    totals.to_csv(out / 'S10_correct_incorrect_by_seed.csv')
    long = pd.DataFrame(confusions)
    long.to_csv(out / 'S11_confusions_by_seed.csv', index=False)
    focus_pairs = [('Immune cells', 'Stroma'), ('Stroma', 'Immune cells'), ('Stroma', 'Other'),
                   ('Stroma', 'Tumor'), ('Other', 'Stroma'), ('Other', 'Tumor')]
    keys = ['reference_class', 'predicted_class', 'seed']
    wide = long.pivot(index=keys, columns='model', values=['count', 'row_percent'])
    focus = wide.loc[pd.MultiIndex.from_tuples([(*pair, seed) for pair in focus_pairs for seed in SEEDS], names=keys)]
    focus = focus.copy()
    focus.columns = [f'{metric}_{model}' for metric, model in focus.columns]
    for metric in ('count', 'row_percent'):
        focus[f'{metric}_delta_student_minus_teacher'] = focus[f'{metric}_small_single_KD'] - focus[f'{metric}_teacher']
    focus.to_csv(out / 'S11_paired_confusions_by_seed.csv')
    focus.groupby(level=keys[:2], sort=False).agg(['mean', 'std']).to_csv(out / 'S11_paired_confusions_mean_sd.csv')
    plot_class_errors(totals, data, out)
    plot_confusions(matrices, out)
    print(f'S10–S11 input: {source}', flush=True)


def plot_class_errors(totals, data, out):
    names = {'teacher': 'Teacher', 'small_single_KD': 'Small single + KD'}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
    locations = np.arange(len(totals))
    left.barh(locations, totals.correct, color='#b6bfc7', label='Correct')
    left.barh(locations, totals.incorrect, left=totals.correct, color='#2b748c', label='Incorrect')
    left.set(yticks=locations, yticklabels=[f'{names[model]} · {seed}' for model, seed in totals.index],
             xlabel='Test patches', title='A  Correct and incorrect classifications')
    left.invert_yaxis()
    left.legend(fontsize=8)
    for model, offset, color in zip(CLASS_MODELS, [-.15, .15], ['#705286', '#197d85'], strict=True):
        error = data.loc[data.model == model].assign(error=lambda frame: 100 * (1 - frame.recall))
        values = error.groupby('class').error.agg(['mean', 'std']).reindex(CLASSES)
        right.errorbar(values['mean'], np.arange(len(CLASSES)) + offset, xerr=values['std'],
                       fmt='o', color=color, label=names[model], ms=4)
    right.set(yticks=np.arange(len(CLASSES)), yticklabels=CLASSES, xlabel='Error rate (%)',
              title='B  Error rates by tissue class')
    right.invert_yaxis()
    right.legend(fontsize=8)
    fig.savefig(out / 'Figure_S4_class_errors.png', dpi=300)
    plt.close(fig)


def plot_confusions(matrices, out):
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True, layout='constrained')
    names = ('A  ConvNeXt-Tiny teacher', 'B  Small single + KD')
    labels = ('Immune', 'Necrosis', 'Other', 'Stroma', 'Tumor', 'Alveoli', 'Background')
    for ax, model, name in zip(axes, CLASS_MODELS, names, strict=True):
        values = 100 * np.mean([matrices[model, seed] / TEST_SUPPORT[:, None] for seed in SEEDS], axis=0)
        heat = ax.imshow(values, cmap='Blues', vmin=0, vmax=100)
        ax.set(title=name, xlabel='Predicted class', xticks=range(len(labels)), yticks=range(len(labels)),
               yticklabels=labels)
        ax.set_xticklabels(labels, rotation=35, ha='right')
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=8,
                    color='white' if value >= 55 else '#203448')
        for i, j in [(0, 3), (3, 0)]:
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor='#a54b1e', linewidth=1.6))
    axes[0].set_ylabel('Reference class')
    fig.colorbar(heat, ax=axes, label='Mean row-normalized prediction (%)', shrink=.80)
    fig.savefig(out / 'Figure_S5_confusions.png', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True, help='Completed original 57-run study.')
    parser.add_argument('--pretrained-root', type=Path, required=True, help='Completed six-run ImageNet comparison.')
    parser.add_argument('--output-root', type=Path, required=True, help='Destination for S1–S7, S10–S11 and figures.')
    args = parser.parse_args()
    out = args.output_root.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_root, pretrained_root = args.run_root.expanduser(), args.pretrained_root.expanduser()
    write_training_tables(run_root, pretrained_root, out)
    plot_histories(run_root, pretrained_root, out)
    write_class_reports(run_root, out)
    print(f'Revision tables and figures: {out}')


if __name__ == '__main__':
    main()
