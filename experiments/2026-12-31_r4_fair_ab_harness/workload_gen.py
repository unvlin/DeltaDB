#!/usr/bin/env python3
"""Deterministic Workload Generator, Equal-Budget Calculator & Randomized A/B Scheduler.

Part of the DeltaDB Round 4 Fair Production A/B Harness.
Zero external dependencies beyond Python standard library (runs on any CPU or GPU host).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class BudgetSpec:
    """Equal effective GPU HBM adapter budget accounting for all fixed overheads."""
    hbm_budget_mib: float
    full_lora_mib: float = 18.0       # Qwen3-8B down_proj r=16 BF16 (18 MiB)
    dedup_lora_mib: float = 9.0       # Private r=8 BF16 (9 MiB)
    shared_prior_mib: float = 9.0     # Global shared r=8 BF16 prior (9 MiB)
    promo_scratch_mib: float = 2.75   # DeltaDB GPU promotion scratch (2.75 MiB)
    compact_state_kib: float = 352.0  # FP32 compact state (352 KiB)

    def vllm_max_loras(self) -> int:
        """Number of full 18 MiB BF16 LoRAs fitting inside hbm_budget_mib."""
        return max(1, int(self.hbm_budget_mib // self.full_lora_mib))

    def deltadb_net_mib(self) -> float:
        """Net HBM available for DeltaDB caches after fixed shared prior + scratch."""
        return max(0.0, self.hbm_budget_mib - self.shared_prior_mib - self.promo_scratch_mib)

    def deltadb_max_dedup_loras(self) -> int:
        """Max deduplicated 9 MiB LoRAs fitting in DeltaDB's equal HBM budget."""
        return max(0, int(self.deltadb_net_mib() // self.dedup_lora_mib))

    def deltadb_max_states(self) -> int:
        """Max 352 KiB compact states fitting in DeltaDB's equal HBM budget."""
        return max(1, int((self.deltadb_net_mib() * 1024.0) // self.compact_state_kib))

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "vllm_max_loras": self.vllm_max_loras(),
            "deltadb_net_mib": round(self.deltadb_net_mib(), 3),
            "deltadb_max_dedup_loras": self.deltadb_max_dedup_loras(),
            "deltadb_max_states": self.deltadb_max_states(),
        }


def zipf_probabilities(n_tenants: int, alpha: float) -> List[float]:
    """Exact normalized Zipf PMF over tenant IDs 0..n_tenants-1."""
    if n_tenants <= 0:
        raise ValueError("n_tenants must be positive")
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n_tenants)]
    total = sum(weights)
    return [w / total for w in weights]


def generate_batch_trace(
    *,
    n_tenants: int,
    alpha: float,
    batch_size: int,
    n_batches: int,
    prompt_len: int,
    decode_len: int,
    seed: int = 20261231,
) -> Dict[str, Any]:
    """Generate a deterministic multi-tenant batch trace with SHA-256 fingerprint."""
    rng = random.Random(seed)
    probs = zipf_probabilities(n_tenants, alpha)
    cdf: List[float] = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0

    def sample_uid() -> int:
        u = rng.random()
        lo, hi = 0, n_tenants - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return lo

    batches: List[List[int]] = []
    for _ in range(n_batches):
        batches.append([sample_uid() for _ in range(batch_size)])

    payload = {
        "n_tenants": n_tenants,
        "alpha": alpha,
        "batch_size": batch_size,
        "n_batches": n_batches,
        "prompt_len": prompt_len,
        "decode_len": decode_len,
        "seed": seed,
        "batches": batches,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["trace_sha256"] = hashlib.sha256(canon).hexdigest()
    return payload


def generate_randomized_ab_schedule(
    systems: Sequence[str],
    n_rounds: int,
    seed: int = 20261231,
) -> List[List[str]]:
    """Generate counterbalanced randomized execution order across rounds.

    For 2 systems, alternates AB / BA with random coin flip per pair of rounds so
    neither system systematically runs first or last (eliminates thermal/cache drift).
    For >2 systems, shuffles each round deterministically with seeded RNG.
    """
    sys_list = list(systems)
    if len(sys_list) < 2:
        raise ValueError("Need at least 2 systems for an A/B schedule")
    rng = random.Random(seed)
    schedule: List[List[str]] = []
    if len(sys_list) == 2:
        a, b = sys_list
        for r in range(0, n_rounds, 2):
            pair = [[a, b], [b, a]]
            if rng.random() < 0.5:
                pair.reverse()
            schedule.append(pair[0])
            if r + 1 < n_rounds:
                schedule.append(pair[1])
    else:
        for _ in range(n_rounds):
            order = list(sys_list)
            rng.shuffle(order)
            schedule.append(order)
    return schedule


if __name__ == "__main__":
    budget = BudgetSpec(hbm_budget_mib=288.0)
    trace = generate_batch_trace(
        n_tenants=100, alpha=1.0, batch_size=16, n_batches=10,
        prompt_len=1024, decode_len=32, seed=42,
    )
    sched = generate_randomized_ab_schedule(["vllm_multilora", "deltadb_real"], n_rounds=6, seed=42)
    print(json.dumps({"budget": budget.to_dict(), "trace_sha256": trace["trace_sha256"], "schedule": sched}, indent=2))
