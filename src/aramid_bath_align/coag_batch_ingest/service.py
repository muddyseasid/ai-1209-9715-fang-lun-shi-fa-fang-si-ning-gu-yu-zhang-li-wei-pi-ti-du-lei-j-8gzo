"""Batch ingestion, time-window leakage guard, and micro-batch slicing service."""

import hashlib
import json
from typing import Iterable

from aramid_bath_align.coag_batch_ingest.contracts import (
    AramidAssaySample,
    BathSlot,
    IngestedBatch,
    MicroBatchSlice,
    WindowBoundaryError,
    WindowPolicy,
)


def compute_payload_digest(
    samples: Iterable[AramidAssaySample],
    rule_version: str,
    window_start_ms: int,
    window_end_ms: int,
) -> str:
    """Compute an order-invariant canonical SHA-256 digest of a batch payload."""
    canonical_rows = sorted(
        (
            s.assay_ts_ms,
            s.lane_id,
            s.sample_id,
            repr(s.dmso_pct),
            repr(s.bath_temp_c),
            repr(s.tow_tension_cn),
            repr(s.draw_ratio),
            repr(s.break_risk_label),
        )
        for s in samples
    )
    blob = json.dumps(
        {
            "rule_version": rule_version,
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
            "rows": canonical_rows,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class CoagBatchIngestor:
    """Ingests raw coagulation bath assays and slices them into padded micro-batches."""

    def coerce_samples(
        self,
        records: Iterable[AramidAssaySample | dict[str, object]],
    ) -> list[AramidAssaySample]:
        result: list[AramidAssaySample] = []
        seen_ids: set[str] = set()
        for item in records:
            sample = item if isinstance(item, AramidAssaySample) else AramidAssaySample.from_mapping(item)
            if sample.sample_id in seen_ids:
                raise WindowBoundaryError(f"duplicate sample_id {sample.sample_id!r} in batch")
            seen_ids.add(sample.sample_id)
            result.append(sample)
        return result

    def guard_time_window(
        self,
        samples: Iterable[AramidAssaySample],
        policy: WindowPolicy,
    ) -> tuple[list[AramidAssaySample], tuple[str, ...], tuple[str, ...]]:
        """Filter samples strictly within [window_start_ms - late_grace_ms, window_end_ms]."""
        policy.validate()
        lower_bound = policy.window_start_ms - policy.late_grace_ms
        accepted: list[AramidAssaySample] = []
        expired: list[str] = []
        future: list[str] = []
        for sample in samples:
            if sample.assay_ts_ms > policy.window_end_ms:
                future.append(sample.sample_id)
                if policy.reject_future_strict:
                    raise WindowBoundaryError(
                        f"future bath assay leak detected: sample={sample.sample_id} "
                        f"ts={sample.assay_ts_ms} > window_end={policy.window_end_ms}"
                    )
                continue
            if sample.assay_ts_ms < lower_bound:
                expired.append(sample.sample_id)
                continue
            accepted.append(sample)
        return accepted, tuple(expired), tuple(future)

    def slice_micro_batches(
        self,
        samples: list[AramidAssaySample],
        batch_size: int,
        pad_tail: bool = True,
    ) -> tuple[MicroBatchSlice, ...]:
        """Slice accepted samples into micro-batches with optional tail padding slots."""
        if batch_size <= 0:
            raise WindowBoundaryError("batch_size must be positive")
        if not samples:
            return ()
        slices: list[MicroBatchSlice] = []
        slot_seq = 0
        for slice_idx, start in enumerate(range(0, len(samples), batch_size)):
            chunk = samples[start : start + batch_size]
            slots: list[BathSlot] = []
            for sample in chunk:
                slots.append(
                    BathSlot(
                        slot_index=slot_seq,
                        is_pad=False,
                        sample=sample,
                        canonical_key=(sample.assay_ts_ms, sample.lane_id, sample.sample_id),
                    )
                )
                slot_seq += 1
            pad_needed = (batch_size - len(chunk)) if pad_tail else 0
            for pad_idx in range(pad_needed):
                slots.append(
                    BathSlot(
                        slot_index=slot_seq,
                        is_pad=True,
                        sample=None,
                        canonical_key=(2**62, "~pad", f"pad-{slice_idx}-{pad_idx}"),
                    )
                )
                slot_seq += 1
            slices.append(
                MicroBatchSlice(
                    slice_index=slice_idx,
                    slots=tuple(slots),
                    real_count=len(chunk),
                    pad_count=pad_needed,
                )
            )
        return tuple(slices)

    def ingest(
        self,
        batch_id: str,
        records: Iterable[AramidAssaySample | dict[str, object]],
        policy: WindowPolicy,
        rule_version: str,
        base_revision: int,
    ) -> IngestedBatch:
        """Validate, guard time window, compute digest, and slice into micro-batches."""
        if not batch_id.strip():
            raise WindowBoundaryError("batch_id must be non-empty")
        coerced = self.coerce_samples(records)
        accepted, expired_ids, future_ids = self.guard_time_window(coerced, policy)
        slices = self.slice_micro_batches(accepted, policy.batch_size, pad_tail=policy.pad_tail)
        digest = compute_payload_digest(
            accepted,
            rule_version=rule_version,
            window_start_ms=policy.window_start_ms,
            window_end_ms=policy.window_end_ms,
        )
        return IngestedBatch(
            batch_id=batch_id,
            rule_version=rule_version,
            base_revision=base_revision,
            payload_digest=digest,
            window_start_ms=policy.window_start_ms,
            window_end_ms=policy.window_end_ms,
            micro_batches=slices,
            accepted_count=len(accepted),
            expired_sample_ids=expired_ids,
            blocked_future_ids=future_ids,
        )
