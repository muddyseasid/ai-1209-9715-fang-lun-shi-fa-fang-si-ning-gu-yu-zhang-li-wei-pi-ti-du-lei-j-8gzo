"""Contracts for parity verification, fault replay, and linear scaling benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    """Result of comparing single-row, micro-batch, full-batch, shuffled, and sharded modes."""

    all_matched: bool
    sample_count: int
    max_weight_diff: float
    max_grad_diff: float
    mode_weights: dict[str, tuple[float, ...]]
    mode_details: dict[str, str]


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Summary of adversarial fault-replay checks and five-way parity."""

    passed: bool
    parity: FiveWayParityReport
    checks: dict[str, bool]
    diagnostics: dict[str, object]


@dataclass(frozen=True, slots=True)
class LinearBenchReport:
    """Throughput, latency, and peak memory metrics from O(N) benchmark."""

    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_slice_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    scaling_ratio: float
    canonical_checksum: str
