"""Contracts for tow padding mask, sentinel isolation, and feature scaling."""

from dataclasses import dataclass


class MaskingVersionError(ValueError):
    """Raised when batch rule_version disagrees with the active rule snapshot."""


@dataclass(frozen=True, slots=True)
class FeatureMomentStats:
    """Anchor-shifted summary statistics over active non-padded samples."""

    valid_count: int
    means: tuple[float, ...]
    variances: tuple[float, ...]
    stds: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MaskedBathRecord:
    """Aligned feature record with explicit validity mask and canonical key."""

    canonical_key: tuple[int, str, str]
    sample_id: str
    lane_id: str
    assay_ts_ms: int
    active: bool
    is_pad: bool
    is_sentinel: bool
    sentinel_reason: str
    weight: float
    features: tuple[float, float, float, float]
    target: float
    raw_tension_cn: float


@dataclass(frozen=True, slots=True)
class MaskedMicroBatch:
    """Masked micro-batch preserving slot layout with zero-weight invalid slots."""

    slice_index: int
    records: tuple[MaskedBathRecord, ...]
    valid_count: int
    pad_count: int
    sentinel_count: int


@dataclass(frozen=True, slots=True)
class MaskedBatchBundle:
    """Masked and rule-scaled micro-batches ready for exact Decimal reduction."""

    batch_id: str
    rule_version: str
    base_revision: int
    payload_digest: str
    micro_batches: tuple[MaskedMicroBatch, ...]
    moment_stats: FeatureMomentStats
    total_valid: int
    total_padded: int
    total_sentinels: int
    quarantined_sample_ids: tuple[str, ...]
