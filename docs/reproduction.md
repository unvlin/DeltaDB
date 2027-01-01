# Reproduction

Run `make test` for CPU lifecycle and concurrent MVCC verification. The R24 CPU driver also regenerates Table 10/12 per-operation records:

```bash
python DeltaDB-Artifact/scripts/exp8_v5_lifecycle.py --out-json /tmp/deltadb-lifecycle.json
python experiments/2027-01-01_r24_real_rerun_and_verify/r24_cpu_table10_table12.py
```

GPU experiments require Linux, compatible NVIDIA hardware, CUDA and study-specific PyTorch builds. The original studies used H100 and RTX 4090; vLLM comparison used vLLM 0.12.0. Install PyTorch for the appropriate CUDA build and the optional dependencies: transformers, safetensors, matplotlib, huggingface_hub, vllm and peft. Inspect individual command-line options and stage variables before running.

MemDelta source: https://github.com/Tasselszcx/MemDelta. Acquire Qwen/Qwen3-8B, answerdotai/ModernBERT-base and Tassels-zcx/MemDelta independently from Hugging Face. For the legacy drivers, stage source at /tmp/deltadb-work/repo, models at /tmp/deltadb-work/assets, writer checkpoint at /tmp/deltadb-work/ckpt/writer.safetensors. Some studies use M10_STAGE_DIR, M12_STAGE_DIR, R24_STAGE_DIR or R25_STAGE_DIR. Consult each driver for the exact compiler and checkpoint layout. External EdgeVDB-dependent studies additionally need their compatible native library.

The original production anchor used a specific fine-tuned base model; the public model default is an alternative and must be identified as such in new reports. Keep original weights and exact software versions for an exact replication. Selected paper-associated original measurement records are in [the measurement archive](../supplementary/measurements/README.md). Do not compare new timings across different hardware or model revisions without recording the differences.
