# Measurement archive

This directory contains numerical records from the paper-associated experimental archive. Verify downloaded files with `shasum -a 256 -c SHA256SUMS.txt` from this directory. `MANIFEST.json` records the released and original archive SHA-256 digests. Files marked `metadata_redacted` have local host/path metadata or third-party query text/entity labels removed; timing, numerical scores, ranked IDs, hashes and experimental conditions are preserved. The original data package is retained by the authors.

- `R24_Table2`: 50,000 measured batches in NPZ and associated summary.
- `R25_Tier1B`: 360 per-request records, barrier traces, WAL and 95 synthetic-session delta sidecars. The Part A pre-compaction replay map references `wal_gen1.jsonl`; its byte-identical archived name is `wal_gen1_pre_compact_audit.jsonl`.
- `H100_Lifecycle`, `H100_Production`, `Storage_NVMe_DRAM`, `CPU_Lifecycle`: original experiment outputs supplied for lifecycle, same-tier and persistence evaluations.

Model checkpoints and external model downloads are not bundled.
