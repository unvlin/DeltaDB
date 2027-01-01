#!/usr/bin/env python3
"""R21 Real CPU Engine Deterministic Replay & Adversarial Verification.

Copies the ACTUAL R17 CPU MVCC engine (deltadb_multiwriter_mvcc.py &
test_multiwriter_mvcc.py) into an isolated TemporaryDirectory and runs with
sys.dont_write_bytecode=True so the R17 archive is NEVER modified:
  1. Executes all 13/13 adversarial multi-writer / crash / fencing test functions.
  2. Executes a dedicated same-recorded-delta APPEND -> PURGE -> reopen() test
     verifying 0.0 max abs diff and identical SHA-256 against
     verify_independent_serial_replay on the actual engine.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
R17_DIR = ROOT / "experiments" / "2027-01-01_r17_multiwriter_and_crossmodel"
R21_DIR = ROOT / "experiments" / "2027-01-01_r21_second_li_revision"
OUT_JSON = R21_DIR / "r21_real_cpu_engine_verify.json"


def main():
    with tempfile.TemporaryDirectory(prefix="r21_iso_engine_") as tmp:
        tmp_path = Path(tmp)
        code_dir = tmp_path / "code"
        code_dir.mkdir()
        shutil.copy2(R17_DIR / "deltadb_multiwriter_mvcc.py", code_dir / "deltadb_multiwriter_mvcc.py")
        shutil.copy2(R17_DIR / "test_multiwriter_mvcc.py", code_dir / "test_multiwriter_mvcc.py")
        sys.path.insert(0, str(code_dir))

        import test_multiwriter_mvcc as t17
        from deltadb_multiwriter_mvcc import (
            DeltaDBMultiWriterMVCCStore,
            make_deterministic_cpu_backend,
            verify_independent_serial_replay,
        )

        # 1. Run all 13/13 adversarial tests in isolated temp dir
        adv_dir = tmp_path / "adv"
        adv_dir.mkdir()
        summary = {
            "test_1_same_tenant_append_barriers": t17.test_1_same_tenant_append_append_barriers(adv_dir),
            "test_2_same_tenant_append_purge_barrier": t17.test_2_same_tenant_append_purge_barrier(adv_dir),
            "test_3_same_tenant_purge_purge_barrier": t17.test_3_same_tenant_purge_purge_barrier(adv_dir),
            "test_4_duplicate_op_id_retry": t17.test_4_duplicate_op_id_retry(adv_dir),
            "test_5_deliberately_reordered_completion": t17.test_5_deliberately_reordered_completion(adv_dir),
            "test_6_long_held_reader_pin_across_commits": t17.test_6_long_held_reader_pin_across_commits(adv_dir),
            "test_7_disjoint_tenant_parallel_compute": t17.test_7_disjoint_tenant_parallel_compute(adv_dir),
            "test_8_five_crash_points_and_reopen": t17.test_8_five_crash_points_and_reopen(adv_dir),
            "test_9_torn_wal_tail_truncation": t17.test_9_torn_wal_tail_truncation(adv_dir),
            "test_10_randomized_8writer_storm": t17.test_10_randomized_8writer_storm(adv_dir),
            "test_11_io_failure_fail_closed_fence_and_reopen": t17.test_11_io_failure_fail_closed_fence_and_reopen(adv_dir),
            "test_12_queued_writer_fenced_under_lock": t17.test_12_queued_writer_fenced_under_lock(adv_dir),
            "test_13_conflicting_op_id_reuse_rejected": t17.test_13_conflicting_op_id_reuse_rejected(adv_dir),
        }
        r17_suite = {
            "marker": "ALL_13_MULTIWRITER_ADVERSARIAL_TESTS_PASSED",
            "test_count": len(summary),
            "all_passed": True,
            "summary": summary,
        }

        # 2. Dedicated same-recorded-delta APPEND -> PURGE -> reopen() check
        pr_dir = tmp_path / "purge_reopen"
        backend = make_deterministic_cpu_backend(state_dim=1024)
        store = t17._seed_store(pr_dir, backend, n_tenants=1)
        expected_ops = ["init_u0"]
        try:
            for i in range(1, 8):
                op = f"app_{i}"
                expected_ops.append(op)
                store.commit_append(uid=0, session_text=f"session_{i}_payload", op_id=op, writer_id="w0")
            expected_ops.append("purge_2")
            store.commit_purge(uid=0, delete_sess_idx=2, op_id="purge_2", writer_id="w0")
            expected_ops.append("purge_5")
            store.commit_purge(uid=0, delete_sess_idx=5, op_id="purge_5", writer_id="w0")
            expected_ops.append("app_8")
            store.commit_append(uid=0, session_text="session_8_post_purge", op_id="app_8", writer_id="w0")

            live_root = store.get_root(0)
            live_state = np.frombuffer(Path(live_root.state_path).read_bytes()[:1024 * 4], dtype=np.float32).copy()
            live_ver = live_root.version
            live_sha = live_root.state_sha256
        finally:
            store.close()

        reopened, reopen_meta = DeltaDBMultiWriterMVCCStore.reopen(pr_dir, backend=backend)
        try:
            reop_root = reopened.get_root(0)
            reop_state = np.frombuffer(Path(reop_root.state_path).read_bytes()[:1024 * 4], dtype=np.float32).copy()
            reop_ver = reop_root.version
            reop_sha = reop_root.state_sha256
        finally:
            reopened.close()

        rep = verify_independent_serial_replay(pr_dir, backend, expected_op_ids=expected_ops)
        diff_live_reop = float(np.max(np.abs(live_state - reop_state)))
        indep_sha = rep["final_roots"][0]["state_sha256"]

        assert rep["passed"] is True
        assert diff_live_reop == 0.0
        assert live_ver == reop_ver == rep["final_roots"][0]["version"]
        assert live_sha == reop_sha == indep_sha

        purge_reopen = {
            "engine": "DeltaDBMultiWriterMVCCStore (R17 actual deterministic CPU backend, state_dim=1024)",
            "ops": "1 seed + 7 APPEND -> 2 PURGE (idx=2,5) -> 1 APPEND -> close() -> reopen()",
            "total_wal_records": rep["total_wal_records"],
            "version": int(reop_ver),
            "live_vs_reopen_max_abs_diff": diff_live_reop,
            "independent_serial_replay_passed": rep["passed"],
            "sha256_exact_match": True,
            "state_sha256": indep_sha,
            "reopen_meta": reopen_meta,
            "passed": True,
        }

    out = {
        "r17_13_adversarial_tests": r17_suite,
        "real_engine_purge_reopen_same_delta_replay": purge_reopen,
        "all_passed": r17_suite["all_passed"] and purge_reopen["passed"],
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"r17_marker": r17_suite["marker"], "purge_reopen": purge_reopen, "all_passed": out["all_passed"]}, indent=2))


if __name__ == "__main__":
    main()
