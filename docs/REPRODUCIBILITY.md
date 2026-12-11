# Reproducibility Notes

The public workflows start from the official MIHIC dataset. The README gives the commands for the original study, quantization, and revision analyses.

## What is fixed

The paper settings are encoded in `reproduce_mihic.py` and `mihic_pipeline.py`, including architecture definitions, seeds, optimization settings, knowledge-distillation parameters, preprocessing, checkpoint selection, calibration, and reporting.

## Resume behavior

Each completed model/seed run writes its checkpoint and summary into the output directory. Re-running the workflow reuses completed runs, allowing interrupted experiments to continue.

## Pretrained weights

ConvNeXt-Tiny, RepViT, MobileNetV4, and SHViT use pretrained weights supplied by torchvision/timm. These may be downloaded automatically on first use.

## Numerical variation

Fixed random seeds and deterministic cuDNN settings reduce run-to-run variation, but bitwise identity across different GPUs, CUDA/cuDNN versions, PyTorch builds, and operating systems is not guaranteed.

## Hardware measurements

Latency, throughput, and peak GPU memory are measured using synthetic FP32 model-only inputs. They are intended for within-environment comparison and should not be interpreted as end-to-end slide-processing latency.

## Stain-specific Macro-F1 in Figure 5

For each stain, Macro-F1 is the unweighted mean of the class-specific F1 scores for the classes present in that stain's ground-truth test labels. The same class set is used for every model and seed within a stain. Figure 5 shows the mean and standard deviation across seeds 42, 123, and 2026 for each model and stain.

See the [report regeneration instructions in the README](../README.md#regenerate-reports-from-a-completed-run) to rebuild Figure 5 and its tables from the saved test predictions.

## Post-training INT8 quantization

The [INT8 notebook](../MIHIC_INT8_ThreeSeeds.ipynb) exports the validation-selected Small single + KD checkpoints for seeds 42, 123, and 2026 to FP32 ONNX (opset 17) and checks agreement with PyTorch on eight training patches. Static quantization uses ONNX Runtime 1.31.1, QDQ format, signed 8-bit weights and activations, per-channel weight quantization, and MinMax calibration. The same 1,000 training patches are used for each checkpoint, with at least one patch from each of the 72 observed stain and tissue class combinations.

Each FP32 and INT8 pair is evaluated on the same 65,437 official test patches. NLL and ECE use the unscaled model probabilities. The notebook reports the mean, sample standard deviation, and paired INT8 minus FP32 differences across the three seeds.

The CPU benchmark uses the ONNX Runtime CPU execution provider with eight intra-operator threads, one inter-operator thread, and identical synthetic FP32 inputs for both models. The reported experiment ran on an Intel Core Ultra 7 265K under WSL2. Batch-1 latency is the median of 40 timed calls after 10 warm-up calls. Batch-64 throughput is calculated from the median latency of 20 timed calls after five warm-up calls. The notebook saves operator profiling and the hardware and software configuration alongside the results. Follow the [README instructions](../README.md#5-reproduce-the-int8-experiment) to reproduce Table 6 and Figure 6.

## Revision analyses

The additional EfficientNet-B0 and MobileNetV3-Small runs use torchvision ImageNet-1K V1 initialization and a freshly initialized classifier. Their starting learning rate is `3e-4`. The original from-scratch baselines use `1e-3`. Therefore the paired differences describe initialization together with its associated learning-rate setting. Table S6 counts 63 runs across the original and additional configurations. Epoch counts and selected checkpoints come from the run summaries, and Figure S1 uses seed-42 epoch histories. Training Macro-F1 for the two new baselines was measured online while parameters were updated.

### Original efficiency measurements

Table S7 and Figure S2 use the 19 original seed-42 checkpoints. PyTorch eager inference used synthetic FP32 tensors, `eval()`, and `torch.inference_mode()`. The original benchmark used an NVIDIA GeForce RTX 5090 and an Intel Core Ultra 7 265K under WSL2. GPU batch 1 used 30 warm-up and 100 timed calls. GPU batch 64 used 20 warm-up and 60 timed calls. GPU inference was synchronized before and after each timed loop. CPU batch 1 used eight PyTorch threads and 10 warm-up and 40 timed calls. Peak GPU allocated memory was recorded with batch 64. RepViT used the checkpoint-loaded timm model without a separate reparameterization step.

### ONNX Runtime follow-up

The ORT profiling analysis samples 1,024 held-out patches with seed 4736656, selecting one per observed stain/class stratum and drawing the remainder without replacement. It compares PyTorch CPU FP32 and ONNX Runtime CPU FP32/INT8. With CUDA available it also evaluates PyTorch CUDA FP32 and FP16 autocast with TF32 disabled. PyTorch uses batch 128 and ORT batch 32 for this agreement check. The full-test comparison reads the saved PyTorch and ORT FP32 Macro-F1 values for the same three checkpoints.

The follow-up repeats unprofiled ONNX Runtime CPU timing with eight intra-operator threads, one inter-operator thread, sequential execution, and full graph optimization. It uses 10 warm-up and 40 timed calls at batch 1 and five warm-up and 20 timed calls at batch 64, alternating the FP32/INT8 call order. A separate profile averages five post-warm-up calls per configuration. The operator shares use summed node-event durations as their denominator. Wall-clock timings are reported separately.

### Matched OpenVINO comparison

The second experiment reads the sample list and the model identities saved by the ORT follow-up. It uses the native OpenVINO 2026.5.1 CPU plugin and ONNX Runtime 1.31.1 CPU Execution Provider on the same host and with the same ONNX files. Both runtimes receive identical synthetic FP32 tensors and use an eight-thread limit and one synchronous inference at a time. OpenVINO uses a single stream, a latency hint, an FP32 inference-precision hint, and CPU pinning disabled. Timing excludes model loading, compilation, input preparation, and profiling.

The four conditions are rotated by seed and timed in two blocks with reversed order in the second block. Warm-ups and timing repetitions match the ORT follow-up within each block. Agreement uses the same held-out subset as the ORT follow-up, with batch size 32. The OpenVINO profiling output includes runtime operation labels and the observed CPU capability flags. Instruction-level dispatch remains unverified. Timing depends on hardware and runtime settings.

## Dataset limitation

The official MIHIC release is region-grouped, but patient identifiers sufficient to independently verify patient-disjoint splitting are unavailable. Consequently, the workflow does not claim patient-independent or clinical generalization.
