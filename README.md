# DeltaDB

Research artifact for cost-based materialization of parametric memory for LLM agents.

## Quick start

Use Python 3.10+ in an isolated virtual environment on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-cpu.txt
make test
```

The CPU suite exercises lifecycle, persistence and multiwriter MVCC. See [reproduction notes](docs/reproduction.md) for GPU experiments and staging requirements.

## Repository layout

- `DeltaDB-Artifact/scripts/`: original system and benchmark implementations.
- `experiments/`: additional consistency, concurrency, cross-model, GPU, and statistical study drivers.
- `scripts/verify.sh`: local CPU verification entry point.

The source release includes the experiment drivers. Paper-associated measurement records are linked below. Unpublished manuscripts, model checkpoints and machine-specific orchestration are maintained separately. The public path defaults are adapted for independent use. Historical result hashes refer to the original scripts and records.

## License

MIT. External models, datasets and tools are acquired independently under their upstream terms.

## Supplementary materials and verification

- [Experiment supplement (PDF)](supplementary/supplement.pdf)

Local execution on macOS arm64 (Python 3.12) passed all 13 multiwriter MVCC adversarial tests and all four base lifecycle suites, including the nine-point crash matrix (PyTorch 2.16.0 CPU and zstandard 0.26.0). The H100/RTX 4090 hardware studies have not been rerun in this environment. The supplied Table 2 batch arrays and key replay and same-tier records were independently recomputed or checked.

[Measurement archive](supplementary/measurements/README.md) includes paper-associated batch data, per-request and lifecycle records, and WAL/delta replay evidence from the original archive, alongside public SHA-256 checksums. Further historical experiments and exact model checkpoints may require additional archived inputs. Model weights and external datasets are acquired independently.
