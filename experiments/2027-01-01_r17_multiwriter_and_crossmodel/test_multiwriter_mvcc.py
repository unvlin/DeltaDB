#!/usr/bin/env python3
"""Exhaustive Deterministic Multi-Writer MVCC Adversarial & Stress Test Suite.

Tests EVERY concurrency, linearizability, isolation, and crash-recovery property:
  1. Same-tenant overlapping APPEND / APPEND with threading.Barrier(2) & Barrier(4)
     forcing simultaneous same-root capture -> proves OCC CAS detects conflict,
     retries on latest committed root, zero lost updates, 100% serial replay match.
  2. Same-tenant overlapping APPEND / PURGE with Barrier(2) -> proves exact
     linearized outcome matches independent serial WAL replay.
  3. Same-tenant overlapping PURGE / PURGE with Barrier(2) -> proves idempotent
     or sequential tombstone semantics with zero corruption.
  4. Duplicate op_id retry (both sequential & simultaneous Barrier(4) race) ->
     proves exact-once commit, idempotent_hit=True, zero duplicate commit_seq.
  5. Deliberately reordered compute completion (writer A captures first, sleeps
     60ms; writer B captures same root and commits first) -> proves writer A
     aborts on CAS mismatch, reloads B's committed state, and commits on top.
  6. Long-held reader pin across 12 concurrent commits + repeated gc_unpinned() ->
     proves EBR ref_count keeps pinned snapshot file alive & bit-intact until
     unpinned, after which gc_unpinned() cleanly reclaims it.
  7. Disjoint-tenant lock-free parallel compute (4 writers on 4 disjoint tenants
     with 40ms simulated compute) -> proves wall time << 4x serial compute and
     zero OCC conflict retries on disjoint tenants.
  8. All 5 crash-injection points (`before_wal`, `after_wal_before_state`,
     `after_state_before_manifest`, `after_manifest_before_publish`, `after_publish`)
     + durable reopen() + same-op_id retry after recovery + independent serial replay.
  9. Torn/corrupted WAL tail truncation (appending partial/bit-flipped bytes) ->
     proves reopen() cleanly truncates torn tail and preserves all committed state.
 10. Randomized 8-writer x 4-tenant mixed APPEND/PURGE/duplicate/reader-pin storm
     (120+ ops) -> proves 0 lost updates, 0 duplicate commits, 0 cross-tenant leaks,
     and 100% independent serial WAL replay SHA-256 match!
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from deltadb_multiwriter_mvcc import (
    DeltaDBMultiWriterMVCCStore,
    InjectedCrashError,
    OpIdConflictError,
    StorePoisonedError,
    make_deterministic_cpu_backend,
    sha256_bytes16,
    verify_independent_serial_replay,
)
import deltadb_multiwriter_mvcc as mw_mod


def _seed_store(tmpdir: Path, backend, n_tenants: int = 4) -> DeltaDBMultiWriterMVCCStore:
    store = DeltaDBMultiWriterMVCCStore(tmpdir, backend)
    for u in range(n_tenants):
        q0 = backend.encode_fn(f"init_session_tenant_{u}")
        h0 = backend.update_fn(backend.init_state_fn(), q0)
        store.seed_initial_tenant(u, q0, h0, op_id=f"init_u{u}")
    return store


def test_1_same_tenant_append_append_barriers(base_tmp: Path) -> Dict[str, Any]:
    results = {}
    for n_writers in (2, 4):
        d = base_tmp / f"t1_append_b{n_writers}"
        backend = make_deterministic_cpu_backend(state_dim=512)
        store = _seed_store(d, backend, n_tenants=1)
        b_pre = threading.Barrier(n_writers)
        b_post = threading.Barrier(n_writers)
        op_ids = [f"t1_b{n_writers}_w{i}" for i in range(n_writers)]

        def _worker(i: int) -> Dict[str, Any]:
            return store.commit_append(
                uid=0,
                session_text=f"concurrent_append_b{n_writers}_w{i}",
                op_id=op_ids[i],
                writer_id=f"w{i}",
                pre_compute_barrier=b_pre,
                pre_commit_barrier=b_post,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_writers) as ex:
            recs = list(ex.map(_worker, range(n_writers)))
        store.close()
        rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0"] + op_ids)
        total_retries = sum(r["conflict_retries"] for r in recs)
        assert rep["passed"], f"Replay failed: {rep}"
        assert total_retries >= n_writers - 1, f"Expected >= {n_writers - 1} CAS retries, got {total_retries}"
        assert rep["final_roots"][0]["version"] == 1 + n_writers
        results[f"barrier_{n_writers}"] = {
            "passed": True,
            "final_version": rep["final_roots"][0]["version"],
            "total_conflict_retries": total_retries,
            "wal_records": rep["total_wal_records"],
        }
    return results


def test_2_same_tenant_append_purge_barrier(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t2_append_purge"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=1)
    # Seed a second session so purge of session 0 leaves session 1
    store.commit_append(0, "session_1_base", op_id="t2_s1", writer_id="setup")
    b_pre = threading.Barrier(2)
    b_post = threading.Barrier(2)

    def _w_append():
        return store.commit_append(0, "session_2_race", op_id="t2_app", writer_id="w_app",
                                   pre_compute_barrier=b_pre, pre_commit_barrier=b_post)

    def _w_purge():
        return store.commit_purge(0, delete_sess_idx=0, op_id="t2_prg", writer_id="w_prg",
                                  pre_compute_barrier=b_pre, pre_commit_barrier=b_post)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_w_append)
        f2 = ex.submit(_w_purge)
        r1, r2 = f1.result(), f2.result()
    store.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "t2_s1", "t2_app", "t2_prg"])
    assert rep["passed"], f"Replay failed: {rep}"
    assert (r1["conflict_retries"] + r2["conflict_retries"]) >= 1
    assert rep["final_roots"][0]["version"] == 4
    return {
        "passed": True,
        "append_ver": r1["version"],
        "purge_ver": r2["version"],
        "total_retries": r1["conflict_retries"] + r2["conflict_retries"],
    }


def test_3_same_tenant_purge_purge_barrier(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t3_purge_purge"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=1)
    store.commit_append(0, "s1", op_id="t3_s1")
    store.commit_append(0, "s2", op_id="t3_s2")
    b_pre = threading.Barrier(2)
    b_post = threading.Barrier(2)

    def _p(sidx: int, oid: str):
        return store.commit_purge(0, delete_sess_idx=sidx, op_id=oid, writer_id=f"wp{sidx}",
                                  pre_compute_barrier=b_pre, pre_commit_barrier=b_post)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_p, 0, "t3_p0")
        f2 = ex.submit(_p, 1, "t3_p1")
        r1, r2 = f1.result(), f2.result()
    store.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "t3_s1", "t3_s2", "t3_p0", "t3_p1"])
    assert rep["passed"], f"Replay failed: {rep}"
    assert (r1["conflict_retries"] + r2["conflict_retries"]) >= 1
    assert rep["final_roots"][0]["version"] == 5
    return {
        "passed": True,
        "p0_ver": r1["version"],
        "p1_ver": r2["version"],
        "total_retries": r1["conflict_retries"] + r2["conflict_retries"],
    }


def test_4_duplicate_op_id_retry(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t4_dup_op_id"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=1)
    b_pre = threading.Barrier(4)
    b_post = threading.Barrier(4)

    def _dup_worker(i: int):
        return store.commit_append(
            uid=0, session_text="idempotent_payload", op_id="same_op_id_42",
            writer_id=f"w{i}", pre_compute_barrier=b_pre, pre_commit_barrier=b_post,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        recs = list(ex.map(_dup_worker, range(4)))
    # Also test sequential duplicate retry after commit
    seq_dup = store.commit_append(uid=0, session_text="idempotent_payload", op_id="same_op_id_42", writer_id="w_seq")
    store.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "same_op_id_42"])
    assert rep["passed"], f"Replay failed: {rep}"
    assert rep["final_roots"][0]["version"] == 2
    assert len({r["commit_seq"] for r in recs + [seq_dup]}) == 1
    assert len({r["state_sha256"] for r in recs + [seq_dup]}) == 1
    assert sum(1 for r in recs if not r["idempotent_hit"]) == 1
    assert sum(1 for r in recs if r["idempotent_hit"]) == 3
    assert seq_dup["idempotent_hit"] is True
    return {
        "passed": True,
        "committed_once_ver": rep["final_roots"][0]["version"],
        "concurrent_idempotent_hits": sum(1 for r in recs if r["idempotent_hit"]),
        "sequential_idempotent_hit": seq_dup["idempotent_hit"],
    }


def test_5_deliberately_reordered_completion(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t5_reordered"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=1)
    b_pre = threading.Barrier(2)

    def _slow_first():
        return store.commit_append(
            uid=0, session_text="slow_writer_A", op_id="t5_slow_A",
            writer_id="slow_A", pre_compute_barrier=b_pre, post_compute_sleep_sec=0.06,
        )

    def _fast_second():
        return store.commit_append(
            uid=0, session_text="fast_writer_B", op_id="t5_fast_B",
            writer_id="fast_B", pre_compute_barrier=b_pre, post_compute_sleep_sec=0.0,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(_slow_first)
        fb = ex.submit(_fast_second)
        ra, rb = fa.result(), fb.result()
    store.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "t5_slow_A", "t5_fast_B"])
    assert rep["passed"], f"Replay failed: {rep}"
    assert rb["version"] == 2 and ra["version"] == 3
    assert ra["conflict_retries"] >= 1 and rb["conflict_retries"] == 0
    return {
        "passed": True,
        "fast_B_ver": rb["version"],
        "slow_A_ver": ra["version"],
        "slow_A_retries": ra["conflict_retries"],
    }


def test_6_long_held_reader_pin_across_commits(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t6_long_pin"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=1)
    snap_v1, _ = store.pin_snapshot(0)
    raw_v1_before = Path(snap_v1.state_path).read_bytes()
    sha_v1_before = sha256_bytes16(raw_v1_before[: 512 * 4])

    # Perform 12 commits while snap_v1 is pinned and trigger GC after every commit
    gc_deferred_total = 0
    for i in range(12):
        store.commit_append(0, f"commit_while_pinned_{i}", op_id=f"t6_c{i}")
        gc_res = store.gc_unpinned()
        gc_deferred_total += gc_res["pinned_skipped"]
        assert Path(snap_v1.state_path).exists(), "Pinned snapshot file was reclaimed prematurely!"

    raw_v1_after = Path(snap_v1.state_path).read_bytes()
    assert raw_v1_after == raw_v1_before
    assert sha256_bytes16(raw_v1_after[: 512 * 4]) == sha_v1_before
    assert store.get_refcount(snap_v1.state_path) == 1

    # Unpin and verify GC now cleanly reclaims v1
    store.unpin_snapshot(snap_v1)
    assert store.get_refcount(snap_v1.state_path) == 0
    gc_final = store.gc_unpinned()
    assert not Path(snap_v1.state_path).exists(), "Unpinned obsolete snapshot was not reclaimed!"
    store.close()
    rep = verify_independent_serial_replay(d, backend)
    assert rep["passed"] and rep["final_roots"][0]["version"] == 13
    return {
        "passed": True,
        "commits_while_pinned": 12,
        "gc_deferred_checks": gc_deferred_total,
        "reclaimed_after_unpin": gc_final["reclaimed"],
    }


def test_7_disjoint_tenant_parallel_compute(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t7_disjoint_parallel"
    # 25ms encode + 25ms update = 50ms per writer; 4 writers in parallel should take ~55-90ms, << 200ms serial
    backend = make_deterministic_cpu_backend(state_dim=512, delay_sec=0.025)
    store = _seed_store(d, backend, n_tenants=4)
    b_start = threading.Barrier(4)

    def _w(u: int):
        b_start.wait()
        return store.commit_append(u, f"disjoint_msg_{u}", op_id=f"t7_u{u}", writer_id=f"w{u}")

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        recs = list(ex.map(_w, range(4)))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = store.lock_stats()
    store.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=[f"init_u{u}" for u in range(4)] + [f"t7_u{u}" for u in range(4)])
    assert rep["passed"]
    assert stats["total_conflict_retries"] == 0, f"Disjoint tenants had conflict retries: {stats}"
    assert wall_ms < 140.0, f"Disjoint writers did not execute in parallel (wall={wall_ms:.1f}ms >= 140ms)"
    return {
        "passed": True,
        "n_writers": 4,
        "parallel_wall_ms": round(wall_ms, 2),
        "serial_equivalent_ms": 200.0,
        "speedup_vs_serial": round(200.0 / wall_ms, 2),
        "conflict_retries": stats["total_conflict_retries"],
    }


def test_8_five_crash_points_and_reopen(base_tmp: Path) -> Dict[str, Any]:
    points = [
        "before_wal",
        "after_wal_before_state",
        "after_state_before_manifest",
        "after_manifest_before_publish",
        "after_publish",
    ]
    out: Dict[str, Any] = {}
    for pt in points:
        d = base_tmp / f"t8_crash_{pt}"
        backend = make_deterministic_cpu_backend(state_dim=512)
        store = _seed_store(d, backend, n_tenants=2)
        store.set_crash_hook(pt, count=1)
        crashed = False
        try:
            store.commit_append(0, f"crash_payload_{pt}", op_id=f"op_{pt}", writer_id="w_crash")
        except InjectedCrashError as exc:
            crashed = (exc.point == pt)
        assert crashed, f"Crash hook {pt} did not fire!"
        store.close()

        # Reopen from disk
        recovered, rinfo = DeltaDBMultiWriterMVCCStore.reopen(d, backend)
        if pt == "before_wal":
            assert recovered.get_root(0).version == 1
            # Retry with same op_id MUST succeed cleanly once
            retry_rec = recovered.commit_append(0, f"crash_payload_{pt}", op_id=f"op_{pt}", writer_id="w_retry")
            assert retry_rec["idempotent_hit"] is False
            assert retry_rec["version"] == 2
        else:
            # WAL was fsynced -> MUST be durably recovered to v2 with 0 lost updates!
            assert recovered.get_root(0).version == 2, f"Lost committed update at {pt}: {rinfo}"
            # Retry with same op_id MUST hit idempotency (zero double-apply)!
            retry_rec = recovered.commit_append(0, f"crash_payload_{pt}", op_id=f"op_{pt}", writer_id="w_retry")
            assert retry_rec["idempotent_hit"] is True
            assert retry_rec["version"] == 2
        recovered.close()
        rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "init_u1", f"op_{pt}"])
        assert rep["passed"], f"Replay failed after crash point {pt}: {rep}"
        out[pt] = {
            "passed": True,
            "recovered_version": 2,
            "retry_idempotent_hit": (pt != "before_wal"),
            "rolled_forward": rinfo["rolled_forward_commits"],
            "rebuilt_state_files": rinfo["rebuilt_state_files"],
        }
    return out


def test_9_torn_wal_tail_truncation(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t9_torn_wal"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=1)
    store.commit_append(0, "good_commit_1", op_id="t9_ok1")
    store.close()
    # Append garbage torn tail bytes to WAL
    garbage = b"\xde\xad\xbe\xef" + b"partial_corrupt_frame_bytes"
    with open(d / "wal_delta.bin", "ab") as f:
        f.write(garbage)
    recovered, rinfo = DeltaDBMultiWriterMVCCStore.reopen(d, backend)
    assert rinfo["torn_tail_bytes_truncated"] == len(garbage)
    assert recovered.get_root(0).version == 2
    # Post-recovery append must succeed cleanly
    r3 = recovered.commit_append(0, "post_recovery_commit", op_id="t9_ok2")
    assert r3["version"] == 3
    recovered.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "t9_ok1", "t9_ok2"])
    assert rep["passed"]
    return {"passed": True, "torn_bytes_truncated": rinfo["torn_tail_bytes_truncated"], "final_ver": 3}


def test_10_randomized_8writer_storm(base_tmp: Path) -> Dict[str, Any]:
    d = base_tmp / "t10_storm"
    backend = make_deterministic_cpu_backend(state_dim=512)
    n_tenants = 4
    store = _seed_store(d, backend, n_tenants=n_tenants)
    # Seed 2 extra sessions per tenant so purges have real sessions to tombstone
    expected_ops = [f"init_u{u}" for u in range(n_tenants)]
    for u in range(n_tenants):
        for s in (1, 2):
            oid = f"seed_u{u}_s{s}"
            store.commit_append(u, f"seed_text_u{u}_s{s}", op_id=oid, writer_id="seed")
            expected_ops.append(oid)

    stop_readers = threading.Event()
    reader_checks = {"pins": 0, "sha_mismatches": 0}
    r_lock = threading.Lock()

    def _reader_loop():
        rng = random.Random(999)
        while not stop_readers.is_set():
            u = rng.randrange(n_tenants)
            snap, _ = store.pin_snapshot(u)
            try:
                raw = Path(snap.state_path).read_bytes()[: 512 * 4]
                ok = (sha256_bytes16(raw) == snap.state_sha256)
                with r_lock:
                    reader_checks["pins"] += 1
                    if not ok:
                        reader_checks["sha_mismatches"] += 1
            finally:
                store.unpin_snapshot(snap)
            time.sleep(0.001)

    r_threads = [threading.Thread(target=_reader_loop, daemon=True) for _ in range(2)]
    for rt in r_threads:
        rt.start()

    # 8 concurrent writers performing 120 ops (mix of APPEND, PURGE, and intentional duplicate retries)
    n_writers = 8
    ops_per_writer = 15
    committed_unique_ops: List[str] = []
    op_lock = threading.Lock()

    def _writer_loop(wid: int):
        rng = random.Random(1000 + wid)
        my_app_ops: List[tuple[str, int, str]] = []
        for k in range(ops_per_writer):
            u = rng.randrange(n_tenants)
            roll = rng.random()
            if roll < 0.15 and my_app_ops:
                # Intentional identical duplicate retry of an earlier op_id
                oid, dup_u, dup_txt = rng.choice(my_app_ops)
                store.commit_append(dup_u, dup_txt, op_id=oid, writer_id=f"w{wid}")
            elif roll < 0.30:
                oid = f"storm_w{wid}_k{k}_prg"
                store.commit_purge(u, delete_sess_idx=rng.choice([0, 1]), op_id=oid, writer_id=f"w{wid}")
                with op_lock:
                    committed_unique_ops.append(oid)
            else:
                oid = f"storm_w{wid}_k{k}_app"
                txt = f"storm_payload_w{wid}_k{k}"
                store.commit_append(u, txt, op_id=oid, writer_id=f"w{wid}")
                my_app_ops.append((oid, u, txt))
                with op_lock:
                    committed_unique_ops.append(oid)
            if k % 5 == 0:
                store.gc_unpinned()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_writers) as ex:
        list(ex.map(_writer_loop, range(n_writers)))

    stop_readers.set()
    for rt in r_threads:
        rt.join(timeout=2.0)

    stats = store.lock_stats()
    store.close()
    rep = verify_independent_serial_replay(d, backend, expected_op_ids=expected_ops + committed_unique_ops)
    assert rep["passed"], f"Storm replay failed: {rep}"
    assert reader_checks["sha_mismatches"] == 0
    return {
        "passed": True,
        "unique_ops_committed": len(committed_unique_ops),
        "total_wal_records": rep["total_wal_records"],
        "reader_pins_verified": reader_checks["pins"],
        "reader_sha_mismatches": reader_checks["sha_mismatches"],
        "conflict_retries": stats["total_conflict_retries"],
        "idempotent_hits": stats["total_idempotent_hits"],
        "lock_hold_ms_p99": stats["lock_hold_ms"]["p99"],
        "lock_wait_ms_p99": stats["lock_wait_ms"]["p99"],
    }


def test_11_io_failure_fail_closed_fence_and_reopen(base_tmp: Path) -> Dict[str, Any]:
    """Recoverable OSError after WAL fsync must poison the store fail-closed,
    fence subsequent writers AND readers, and recover cleanly on reopen()."""
    d = base_tmp / "t11_fail_closed_fence"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=2)

    orig_write = mw_mod.write_page_aligned

    def _fail_write(*a, **kw):
        raise OSError("injected state write failure after durable WAL")

    mw_mod.write_page_aligned = _fail_write
    try:
        failed_io = False
        try:
            store.commit_append(0, "payload_after_wal", op_id="t11_op1", writer_id="w1")
        except OSError:
            failed_io = True
        assert failed_io, "OSError was not raised"
    finally:
        mw_mod.write_page_aligned = orig_write

    assert store.is_poisoned is True

    # Next writer MUST be fenced fail-closed
    writer_fenced = False
    try:
        store.commit_append(0, "should_be_fenced", op_id="t11_op2", writer_id="w2")
    except StorePoisonedError:
        writer_fenced = True
    assert writer_fenced, "Second writer was NOT fenced after poisoned durable commit!"

    # Reader pin_snapshot and get_root MUST also be fenced fail-closed
    reader_fenced = False
    try:
        store.pin_snapshot(0)
    except StorePoisonedError:
        reader_fenced = True
    assert reader_fenced, "Reader was NOT fenced after poisoned durable commit!"

    store.close()

    # Reopen resolves durable WAL commit idempotently
    recovered, rinfo = DeltaDBMultiWriterMVCCStore.reopen(d, backend)
    assert recovered.is_poisoned is False
    assert recovered.get_root(0).version == 2
    assert rinfo["rolled_forward_commits"] == 1
    assert rinfo["rebuilt_state_files"] == 1

    # Retrying t11_op1 with identical payload hits idempotency
    dup = recovered.commit_append(0, "payload_after_wal", op_id="t11_op1", writer_id="w1_retry")
    assert dup["idempotent_hit"] is True and dup["version"] == 2

    # New writer proceeds cleanly to v3
    r3 = recovered.commit_append(0, "clean_after_reopen", op_id="t11_op2", writer_id="w2")
    assert r3["version"] == 3 and r3["commit_seq"] == 4
    recovered.close()

    rep = verify_independent_serial_replay(d, backend, expected_op_ids=["init_u0", "init_u1", "t11_op1", "t11_op2"])
    assert rep["passed"], f"Replay failed: {rep}"
    return {
        "passed": True,
        "writer_fenced": writer_fenced,
        "reader_fenced": reader_fenced,
        "rolled_forward": rinfo["rolled_forward_commits"],
        "rebuilt_state_files": rinfo["rebuilt_state_files"],
        "final_version": 3,
    }


def test_12_queued_writer_fenced_under_lock(base_tmp: Path) -> Dict[str, Any]:
    """A writer already waiting on _commit_lock when another writer triggers
    a durable-commit I/O error MUST recheck poisoned state and fail-closed."""
    d = base_tmp / "t12_queued_writer"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=2)

    orig_write = mw_mod.write_page_aligned
    entered_write = threading.Event()
    release_fail = threading.Event()

    def _blocking_fail(*a, **kw):
        entered_write.set()
        release_fail.wait(timeout=2.0)
        raise OSError("delayed state write failure")

    mw_mod.write_page_aligned = _blocking_fail
    res_map: Dict[str, str] = {}

    def _w1():
        try:
            store.commit_append(0, "w1_fail_payload", op_id="t12_w1", writer_id="w1")
            res_map["w1"] = "unexpected_ok"
        except OSError:
            res_map["w1"] = "oserror"

    def _w2():
        entered_write.wait(timeout=2.0)
        # Allow w2 to enter commit_append and queue on _commit_lock while w1 holds it
        threading.Timer(0.03, release_fail.set).start()
        try:
            store.commit_append(1, "w2_queued_payload", op_id="t12_w2", writer_id="w2")
            res_map["w2"] = "unexpected_ok"
        except StorePoisonedError:
            res_map["w2"] = "fenced_poisoned"

    try:
        t1 = threading.Thread(target=_w1)
        t2 = threading.Thread(target=_w2)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    finally:
        mw_mod.write_page_aligned = orig_write
        store.close()

    assert res_map.get("w1") == "oserror", f"w1 result: {res_map}"
    assert res_map.get("w2") == "fenced_poisoned", f"Queued w2 was NOT fenced: {res_map}"
    return {"passed": True, "w1": res_map["w1"], "queued_w2": res_map["w2"]}


def test_13_conflicting_op_id_reuse_rejected(base_tmp: Path) -> Dict[str, Any]:
    """Same op_id reused for different tenant, payload, or op type MUST raise OpIdConflictError
    (both in-memory and after durable reopen), while exact retry returns idempotent_hit=True."""
    d = base_tmp / "t13_op_id_conflict"
    backend = make_deterministic_cpu_backend(state_dim=512)
    store = _seed_store(d, backend, n_tenants=2)
    r1 = store.commit_append(0, "exact_payload_A", op_id="shared_oid", writer_id="w0")
    assert r1["version"] == 2 and not r1["idempotent_hit"]

    # Exact retry succeeds idempotently
    r_idemp = store.commit_append(0, "exact_payload_A", op_id="shared_oid", writer_id="w0_retry")
    assert r_idemp["idempotent_hit"] is True and r_idemp["commit_seq"] == r1["commit_seq"]

    # (a) Different payload on same tenant -> rejected
    rej_payload = False
    try:
        store.commit_append(0, "DIFFERENT_payload_B", op_id="shared_oid", writer_id="w1")
    except OpIdConflictError:
        rej_payload = True
    assert rej_payload, "Different payload reuse was not rejected!"

    # (b) Different tenant -> rejected
    rej_tenant = False
    try:
        store.commit_append(1, "exact_payload_A", op_id="shared_oid", writer_id="w2")
    except OpIdConflictError:
        rej_tenant = True
    assert rej_tenant, "Cross-tenant op_id reuse was not rejected!"

    # (c) Different op type (PURGE with APPEND's op_id) -> rejected
    rej_op = False
    try:
        store.commit_purge(0, delete_sess_idx=0, op_id="shared_oid", writer_id="w3")
    except OpIdConflictError:
        rej_op = True
    assert rej_op, "Cross-op op_id reuse was not rejected!"

    store.close()

    # (d) Verify rejection persists across reopen()!
    rec_store, _ = DeltaDBMultiWriterMVCCStore.reopen(d, backend)
    rej_after_reopen = False
    try:
        rec_store.commit_append(1, "exact_payload_A", op_id="shared_oid", writer_id="w4")
    except OpIdConflictError:
        rej_after_reopen = True
    assert rej_after_reopen, "Cross-tenant op_id reuse after reopen was not rejected!"
    rec_store.close()
    return {
        "passed": True,
        "rejected_different_payload": rej_payload,
        "rejected_different_tenant": rej_tenant,
        "rejected_different_op": rej_op,
        "rejected_after_reopen": rej_after_reopen,
    }


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="deltadb_r17_mw_test_"))
    try:
        summary = {
            "test_1_same_tenant_append_barriers": test_1_same_tenant_append_append_barriers(tmp_root),
            "test_2_same_tenant_append_purge_barrier": test_2_same_tenant_append_purge_barrier(tmp_root),
            "test_3_same_tenant_purge_purge_barrier": test_3_same_tenant_purge_purge_barrier(tmp_root),
            "test_4_duplicate_op_id_retry": test_4_duplicate_op_id_retry(tmp_root),
            "test_5_deliberately_reordered_completion": test_5_deliberately_reordered_completion(tmp_root),
            "test_6_long_held_reader_pin_across_commits": test_6_long_held_reader_pin_across_commits(tmp_root),
            "test_7_disjoint_tenant_parallel_compute": test_7_disjoint_tenant_parallel_compute(tmp_root),
            "test_8_five_crash_points_and_reopen": test_8_five_crash_points_and_reopen(tmp_root),
            "test_9_torn_wal_tail_truncation": test_9_torn_wal_tail_truncation(tmp_root),
            "test_10_randomized_8writer_storm": test_10_randomized_8writer_storm(tmp_root),
            "test_11_io_failure_fail_closed_fence_and_reopen": test_11_io_failure_fail_closed_fence_and_reopen(tmp_root),
            "test_12_queued_writer_fenced_under_lock": test_12_queued_writer_fenced_under_lock(tmp_root),
            "test_13_conflicting_op_id_reuse_rejected": test_13_conflicting_op_id_reuse_rejected(tmp_root),
        }
        out_path = Path(__file__).parent / "r17_multiwriter_adversarial_tests.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("ALL_13_MULTIWRITER_ADVERSARIAL_TESTS_PASSED")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
