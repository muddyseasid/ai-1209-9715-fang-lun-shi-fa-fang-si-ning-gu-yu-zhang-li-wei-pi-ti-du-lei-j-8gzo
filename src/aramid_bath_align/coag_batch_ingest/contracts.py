"""Contracts for aramid coagulation bath ingestion and time-window boundaries."""

from dataclasses import dataclass, field


class WindowBoundaryError(ValueError):
    """Raised when an assay sample violates future or structural window boundaries."""


@dataclass(frozen=True, slots=True)
class AramidAssaySample:
    """Single coagulation bath and tow tension telemetry sample."""

    sample_id: str
    lane_id: str
    assay_ts_ms: int
    dmso_pct: float
    bath_temp_c: float
    tow_tension_cn: float
    draw_ratio: float
    break_risk_label: float

    @classmethod
    def from_mapping(cls, raw: dict[str, object]) -> "AramidAssaySample":
        sample_id = str(raw.get("sample_id", "")).strip()
        lane_id = str(raw.get("lane_id", "")).strip()
        if not sample_id or not lane_id:
            raise WindowBoundaryError("sample_id and lane_id must be non-empty strings")
        return cls(
            sample_id=sample_id,
            lane_id=lane_id,
            assay_ts_ms=int(raw["assay_ts_ms"]),
            dmso_pct=float(raw["dmso_pct"]),
            bath_temp_c=float(raw["bath_temp_c"]),
            tow_tension_cn=float(raw["tow_tension_cn"]),
            draw_ratio=float(raw["draw_ratio"]),
            break_risk_label=float(raw["break_risk_label"]),
        )


@dataclass(frozen=True, slots=True)
class WindowPolicy:
    """Time-window boundaries and micro-batch slicing policy."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 1500
    batch_size: int = 8
    pad_tail: bool = True
    reject_future_strict: bool = True

    def validate(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise WindowBoundaryError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise WindowBoundaryError("late_grace_ms must be >= 0")
        if self.batch_size <= 0:
            raise WindowBoundaryError("batch_size must be > 0")


@dataclass(frozen=True, slots=True)
class BathSlot:
    """Micro-batch slot carrying an assay sample or a zero-weight padding slot."""

    slot_index: int
    is_pad: bool
    sample: AramidAssaySample | None
    canonical_key: tuple[int, str, str]


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """Fixed-size micro-batch slice produced by ingestion."""

    slice_index: int
    slots: tuple[BathSlot, ...]
    real_count: int
    pad_count: int


@dataclass(frozen=True, slots=True)
class IngestedBatch:
    """Validated and sliced batch ready for masking and scaling."""

    batch_id: str
    rule_version: str
    base_revision: int
    payload_digest: str
    window_start_ms: int
    window_end_ms: int
    micro_batches: tuple[MicroBatchSlice, ...]
    accepted_count: int
    expired_sample_ids: tuple[str, ...] = field(default_factory=tuple)
    blocked_future_ids: tuple[str, ...] = field(default_factory=tuple)
