# Measurement archive

This directory contains numerical records from the paper-associated experimental archive. Verify downloaded files with `sha256sum -c SHA256SUMS.txt` (Linux) or `shasum -a 256 -c SHA256SUMS.txt` (macOS) from this directory. `MANIFEST.json` records the released and original archive SHA-256 digests. Files marked `metadata_redacted` have local host/path metadata or third-party query text/entity labels removed; timing, numerical scores, ranked IDs, hashes and experimental conditions are preserved. The original data package is retained by the authors.

- `R24_Table2`: 50,000 measured batches in NPZ and associated summary.
- `R25_Tier1B`: 360 per-request records, barrier traces, WAL and 95 synthetic-session delta sidecars. The Part A pre-compaction replay map references `wal_gen1.jsonl`; its byte-identical archived name is `wal_gen1_pre_compact_audit.jsonl`.
- `H100_Lifecycle`, `H100_Production`, `Storage_NVMe_DRAM`, `CPU_Lifecycle`: original experiment outputs supplied for lifecycle, same-tier and persistence evaluations.

Model checkpoints and external model downloads are not bundled.

## Quick check

From this directory, with NumPy installed, recompute the five-seed paired throughput and P99 ratios for all five workloads: each workload and paired seed contains 1,000 measured batches per engine. The two ratios are computed from the same batch-latency arrays.

```bash
python - <<'PYCODE'
import json
import numpy as np
from pathlib import Path

root = Path("R24_Table2")
summary = json.loads((root / "r24_gpu_table2_microbench.json").read_text())
with np.load(root / "r24_table2_raw_batches.npz", allow_pickle=False) as raw:
    for workload in summary["workloads"]:
        tag = workload["workload"]["tag"]
        pairs = []
        for seed in summary["protocol"]["seeds"]:
            prefix = f"{tag}_s{seed}_"
            baseline = raw[prefix + "mat_lru_total_ms"]
            proposed = raw[prefix + "deltadb_pipe_total_ms"]
            pairs.append((baseline.mean() / proposed.mean(),
                          np.percentile(baseline, 99) / np.percentile(proposed, 99)))
        print(tag, np.mean(pairs, axis=0).round(4))
PYCODE
```

The expected ranges are 1.4094–2.2774 for throughput ratio and 1.7146–2.6217 for P99 ratio. No GPU is needed for this numerical check.
