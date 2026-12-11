# Performance–Efficiency Trade-offs of Compact CNNs Trained with Knowledge Distillation for Tissue Classification in Immunohistochemistry Images

[![MIHIC dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10065510.svg)](https://doi.org/10.5281/zenodo.10065510)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/Code%20license-MIT-green.svg)](LICENSE)

This repository is intentionally **code-first**. It does not redistribute MIHIC images, trained checkpoints, or archived result tables. Download the public MIHIC dataset from its Zenodo record and run the workflows below.

## What the workflow reproduces

The original workflow in step 3 evaluates:

- Nano, Tiny, and Small compact CNNs;
- single-scale and mixed-kernel depthwise processing;
- matched training with and without knowledge distillation;
- ConvNeXt-Tiny teacher and six additional comparator/baseline architectures;
- three fixed seeds: `42`, `123`, and `2026`;
- 19 configurations × 3 seeds = **57 seed-level training runs**;
- classification, AUROC, calibration, class-specific and stain-specific metrics;
- temperature scaling;
- CPU/GPU model-only efficiency measurements;
- final tables, figures, and machine-readable reports.

The revision adds two ImageNet-pretrained baselines (six additional training runs), paired supplemental reports, and FP32–INT8 CPU checks in ONNX Runtime and OpenVINO. See [step 6](#6-reproduce-the-revision-analyses).

## Repository files

```text
README.md
LICENSE
CITATION.cff
requirements.txt
.gitignore

reproduce_mihic.py
mihic_pipeline.py
MIHIC_Reproduce_Full_Study.ipynb
MIHIC_INT8_ThreeSeeds.ipynb

docs/
    DATASET_SETUP.md
    REPRODUCIBILITY.md

revision/
    __init__.py
    report.py
    ort_profile.py
    openvino_benchmark.py
    ptq.py
```

## 1. Download MIHIC

Download the dataset from the official Zenodo record:

https://doi.org/10.5281/zenodo.10065510

Extract it locally. The directory supplied to the code must contain:

```text
train/
val/
test/
```

See [`docs/DATASET_SETUP.md`](docs/DATASET_SETUP.md) for the expected directory structure.

The dataset itself is **not** included in this repository.

## 2. Create the environment

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For the CUDA 12.8 software stack used for the study:

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

## 3. Run the original 57-run experiment

Run the primary training, evaluation, and reporting workflow from the repository root:

```bash
python reproduce_mihic.py \
    --data-root /path/to/MIHIC \
    --output-root MIHIC_reproduction_output
```

The workflow performs:

- dataset audit;
- architecture and dependency checks;
- all 57 training runs;
- validation-based checkpoint selection;
- hardware-efficiency benchmarking;
- final test evaluation;
- calibration analysis;
- temperature scaling;
- class-specific analysis;
- stain-specific analysis;
- report and figure generation.

Completed model/seed runs are stored in the output directory, so interrupted training can be resumed without retraining already completed runs.

### Regenerate reports from a completed run

Use the output directory of a completed run to regenerate the reports, including Figure 5, without retraining.

```bash
python reproduce_mihic.py --report-only --output-root MIHIC_reproduction_output
```

The directory must contain `validation_summary.csv` and the saved test predictions under `test_results/<model>/seed_<seed>/predictions.csv.gz`.

## 4. Notebook option

If preferred, open:

```text
MIHIC_Reproduce_Full_Study.ipynb
```

Set `DATA_ROOT` and `OUTPUT_ROOT` in the configuration cell and run the notebook from top to bottom.

The notebook calls the same reproducibility workflow implemented in `reproduce_mihic.py`; it is not a separate experimental implementation.

## 5. Reproduce the INT8 experiment

From the repository root, install the optional quantization dependencies in the same Python environment used for the notebook.

```bash
python -m pip install onnx==1.23.2 onnxruntime==1.31.1
```

Open [MIHIC_INT8_ThreeSeeds.ipynb](MIHIC_INT8_ThreeSeeds.ipynb). Set `DATA_ROOT` to the MIHIC dataset root and `RUN_ROOT` to the output directory from step 3, or to an existing run with compatible checkpoints. The notebook loads the three validation-selected files at `runs/small_single_KD/seed_<seed>/best.pt` under `RUN_ROOT`, for seeds 42, 123, and 2026. The experiment uses these checkpoints directly and runs on the ONNX Runtime CPU execution provider.

Run the notebook cell to generate `PTQ_Table_FP32_INT8.csv` (Table 6) and `PTQ_Figure_FP32_INT8.png` / `.pdf` (Figure 6). Each run writes to a timestamped subdirectory of `outputs/MIHIC_INT8/`. The results ZIP contains the table, figures, per-seed metrics, and experiment settings. See [the INT8 protocol](docs/REPRODUCIBILITY.md#post-training-int8-quantization).

## 6. Reproduce the revision analyses

### ImageNet-pretrained comparisons and supplementary classification results

Use a separate output directory for the two fine-tuned baselines. Both use ImageNet-1K V1 weights from torchvision and a new seven-class classifier. They use the same three seeds, validation-based checkpoint selection, and deterministic preprocessing as the original study. The initial learning rate is `3e-4` for the pretrained runs and `1e-3` for the original from-scratch versions.

```bash
python reproduce_mihic.py --pretrained-baselines \
    --data-root /path/to/MIHIC \
    --output-root outputs/pretrained_baselines

python -m revision.report \
    --run-root MIHIC_reproduction_output \
    --pretrained-root outputs/pretrained_baselines \
    --output-root outputs/revision_reports
```

The report command reads completed outputs from steps 3 and 6. Point the two root options to existing runs if you already have both. The command uses per-seed test and validation CSVs, epoch histories, the seed-42 efficiency CSV, and saved predictions for the teacher and Small single + KD. If all six corresponding confusion-count CSVs are already available, those can also supply the class and confusion reports.

### CPU profiling, prediction agreement, and runtime comparison

Use the unpacked run directory printed by the step 5 notebook. It should contain `ptq_by_seed.csv` and both ONNX files under `seed_<seed>/` for each seed. The result archive from the notebook contains reports, while the ONNX files stay in the local run directory.

```bash
python -m revision.ort_profile \
    --data-root /path/to/MIHIC \
    --run-root MIHIC_reproduction_output \
    --ptq-root /path/to/three_seeds_run \
    --output-root outputs/revision_reports

python -m pip install openvino==2026.5.1

python -m revision.openvino_benchmark \
    --data-root /path/to/MIHIC \
    --ptq-root /path/to/three_seeds_run \
    --profile-root /path/to/ort_profile_run \
    --output-root outputs/revision_reports
```

Replace `/path/to/ort_profile_run` with the timestamped directory printed by `revision.ort_profile`. The two commands share the same six ONNX files and the same 1,024 held-out patches. The OpenVINO command checks model file hashes and the sample manifest against the preceding run. A CUDA GPU is needed to reproduce the additional CUDA FP32 and FP16-autocast comparisons in Table S8. The ORT and OpenVINO latency measurements use the CPU.

| Output in the revised paper | Source |
| --- | --- |
| Tables S1–S4 | Original test metrics and paired KD/kernel differences from `revision.report` |
| Table S5 | Additional ImageNet baselines and paired comparisons from `revision.report` |
| Table S6 and Figure S1 | Validation-selected and completed epochs, and seed-42 learning curves from `revision.report` |
| Table S7 and Figure S2 | Seed-42 measured efficiency and three-seed Macro-F1 from `revision.report` |
| Table S8 | Prediction agreement and full-test FP32 Macro-F1 comparison from `revision.ort_profile` |
| Table S9 and Figure S3 | ORT wall-clock timing and operator-time breakdown from `revision.ort_profile` |
| Table S10 and Figure S4 | Per-class test performance and correct/incorrect counts from `revision.report` |
| Table S11 and Figure S5 | Paired confusion counts, rates, and matrices from `revision.report` |
| Table S12 | Per-seed latency, matched runtime ratios, prediction agreement, and OpenVINO execution types from `revision.openvino_benchmark` |

See the [revision protocols](docs/REPRODUCIBILITY.md#revision-analyses) for measurement settings and interpretation.

## Fixed paper settings

```text
Seeds:              42, 123, 2026
Maximum epochs:     45
Early stopping:     9 epochs
Warm-up:            3 epochs
Train batch size:   64
Evaluation batch:   128
Optimizer:          AdamW
Scratch/KD LR:      1e-3
Pretrained LR:      3e-4
Weight decay:       1e-4
Label smoothing:    0.05
KD alpha:           0.55
KD temperature:     3.0
Input size:         128 × 128
```

Images are resized to 128 × 128 pixels, converted to tensors, and normalized using ImageNet statistics.

The same deterministic preprocessing pipeline is applied to the training, validation, and test partitions.

Checkpoint selection is based on validation Macro-F1.

## Model configurations

The compact-model analysis includes:

- Nano single-scale;
- Nano mixed-kernel;
- Tiny single-scale;
- Tiny mixed-kernel;
- Small single-scale;
- Small mixed-kernel.

Each compact architecture is trained:

- with knowledge distillation;
- without knowledge distillation.

This yields **12 compact configurations**.

Seven additional reference/comparator configurations are evaluated:

- ConvNeXt-Tiny teacher;
- RepViT M0.9;
- MobileNetV4 Conv Small;
- SHViT-S2;
- EfficientNet-B0;
- MobileNetV3-Small;
- TinyCNN baseline.

In total:

```text
19 configurations × 3 seeds = 57 original training runs
2 additional ImageNet configurations × 3 seeds = 6 revision runs
```

## Knowledge distillation

The teacher is an ImageNet-1K-pretrained ConvNeXt-Tiny model.

The student objective combines weighted label-smoothed cross-entropy with temperature-scaled Kullback–Leibler divergence:

```text
L = (1 − α) L_CE + α T² L_KL

α = 0.55
T = 3.0
```

For every compact architecture, a matched no-distillation control is trained using the same data pipeline and optimization settings.

Teacher logits are cached on normalized training images and associated with student samples through the verified sample-index mapping implemented in the pipeline.

## Output

The output directory created by the user's run contains, among other files:

```text
validation_by_seed.csv
validation_summary.csv
test_by_seed.csv
efficiency.csv

paper_tables/
paper_figures/

runs/
test_results/
audit/

environment.json
protocol.json
```

Figure 5 is saved as `paper_figures/Figure5_Stain_MacroF1.png`. Its per-seed and summary tables are saved under `paper_tables/` as `Figure5_PerStain_BySeed.csv` and `Figure5_PerStain_Summary.csv`. For each stain, Macro-F1 is averaged over the classes present in that stain's ground-truth test labels. Every model and seed uses the same class set for that stain.

The repository does not ship the authors' complete output directory. The goal is to allow users to regenerate the reported analyses from the public MIHIC dataset.

## Computational-efficiency measurements

The workflow reports:

- trainable parameters;
- approximate convolution-plus-linear GMACs;
- checkpoint size;
- GPU batch-1 latency;
- GPU batch-64 throughput;
- CPU batch-1 latency;
- peak GPU inference memory.

Runtime measurements use synthetic FP32 model-only inputs and should not be interpreted as end-to-end whole-slide or clinical workflow latency.

Hardware-specific results may differ across systems.

## Probability calibration

The workflow evaluates:

- negative log-likelihood;
- expected calibration error;
- classwise calibration summaries;
- post-hoc temperature scaling.

Temperature scaling is fitted using validation predictions and evaluated on the corresponding test predictions.

## Reproducibility boundaries

The following limitations should be considered when interpreting or reproducing the study:

- MIHIC uses the released official partitions. Patient-level identifiers sufficient to independently verify patient-disjoint splitting are not available, so the study does not claim patient-independent generalization.
- Three training seeds characterize optimization variability but do not provide patient-level uncertainty estimates.
- Pretrained models, randomly initialized models, and distilled students do not receive identical sources of prior information.
- Runtime measurements are hardware-specific and use synthetic FP32 model-only inputs rather than end-to-end whole-slide processing.
- Approximate GMAC estimates describe model operations and not complete image-processing cost.
- Stain-specific analyses are descriptive because stain subsets contain different class compositions.
- Exact numerical results may vary slightly across hardware/software environments despite fixed seeds and deterministic settings.

More detail is provided in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Data availability

The MIHIC dataset is publicly available via Zenodo:

https://doi.org/10.5281/zenodo.10065510

This repository contains the workflows for the original study and the revision analyses described in steps 3, 5, and 6. The supplementary tables and figures report the results obtained for the manuscript.

The MIHIC image data are not redistributed by this repository.

## Citation

A repository citation is provided through [`CITATION.cff`](CITATION.cff).

When using the MIHIC images, please also cite the dataset creators:

> Wang R, Qiu Y, Wang T, et al. MIHIC: a multiplex IHC histopathological image classification dataset for lung cancer immune microenvironment quantification. *Frontiers in Immunology*. 2024;15:1334348. https://doi.org/10.3389/fimmu.2024.1334348

## License

Source code in this repository is released under the MIT License unless otherwise stated.

MIHIC image data are not redistributed here and remain subject to the terms specified by the original dataset creators and Zenodo record.

## Contact

**Dimitris Kalatzis**

School of Science and Technology  
Hellenic Open University  
Patras, Greece

Email: kalatzis.dimitrios@ac.eap.gr
