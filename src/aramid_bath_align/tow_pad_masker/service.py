"""Masking, broken-tensometer sentinel isolation, and rule-versioned bath scaling."""

from decimal import Decimal, localcontext
import math
from typing import Sequence

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec
from aramid_bath_align.coag_batch_ingest.contracts import AramidAssaySample, IngestedBatch
from aramid_bath_align.tow_pad_masker.contracts import (
    FeatureMomentStats,
    MaskedBatchBundle,
    MaskedBathRecord,
    MaskedMicroBatch,
    MaskingVersionError,
)


def compute_shifted_moments(
    vectors: Sequence[Sequence[float]],
    min_scale_floor: float = 1e-6,
) -> FeatureMomentStats:
    """Compute anchor-shifted mean, variance, and floored std without large-offset cancellation."""
    if not vectors:
        return FeatureMomentStats(valid_count=0, means=(), variances=(), stds=())
    dim = len(vectors[0])
    n = len(vectors)
    floor_var = max(min_scale_floor * min_scale_floor, 1e-18)

    means: list[float] = []
    variances: list[float] = []
    stds: list[float] = []
    with localcontext() as ctx:
        ctx.prec = 34
        n_dec = Decimal(n)
        for col in range(dim):
            col_vals = sorted(Decimal(str(row[col])) for row in vectors)
            anchor = col_vals[0]
            shifted = [val - anchor for val in col_vals]
            mean_shift = sum(shifted, Decimal(0)) / n_dec
            mean_val = anchor + mean_shift
            sq_sum = sum((s - mean_shift) * (s - mean_shift) for s in shifted)
            var_val = sq_sum / n_dec
            var_float = max(float(var_val), 0.0)
            std_float = math.sqrt(max(var_float, floor_var))
            means.append(float(mean_val))
            variances.append(var_float)
            stds.append(std_float)

    return FeatureMomentStats(
        valid_count=n,
        means=tuple(means),
        variances=tuple(variances),
        stds=tuple(stds),
    )


def detect_sentinel(sample: AramidAssaySample) -> str:
    """Return non-empty reason if sample represents a broken tensometer or invalid reading."""
    numeric_fields = (
        sample.dmso_pct,
        sample.bath_temp_c,
        sample.tow_tension_cn,
        sample.draw_ratio,
        sample.break_risk_label,
    )
    if any(not math.isfinite(val) for val in numeric_fields):
        return "non_finite_reading"
    if sample.tow_tension_cn <= -999.0 or sample.tow_tension_cn >= 99999.0:
        return "broken_tensometer_sentinel"
    if sample.tow_tension_cn < 0.0:
        return "negative_tow_tension"
    if sample.dmso_pct < 0.0 or sample.dmso_pct > 100.0:
        return "dmso_pct_out_of_range"
    if sample.draw_ratio <= 0.0 or sample.draw_ratio > 50.0:
        return "draw_ratio_out_of_range"
    if sample.break_risk_label < 0.0 or sample.break_risk_label > 1.0:
        return "risk_label_out_of_range"
    return ""


class TowPadMasker:
    """Applies rule-versioned bath scaling while zeroing padding and sentinel slots."""

    def __init__(self, min_scale_floor: float = 1e-6) -> None:
        self._min_scale_floor = min_scale_floor

    def scale_features(self, sample: AramidAssaySample, rule: BathRuleSpec) -> tuple[float, float, float, float]:
        """Map coagulation bath and tow tension telemetry into deterministic scaled features."""
        temp_delta = (sample.bath_temp_c - rule.ref_temp_c) * rule.temp_coeff
        dmso_dev = (sample.dmso_pct - rule.ref_dmso_pct) / 25.0
        tension_scaled = (sample.tow_tension_cn / 100.0) * (1.0 + temp_delta)
        draw_scaled = (sample.draw_ratio - 1.0) * rule.draw_scale
        cross_term = dmso_dev * draw_scaled
        return (
            round(dmso_dev, 12),
            round(tension_scaled, 12),
            round(draw_scaled, 12),
            round(cross_term, 12),
        )

    def mask_and_scale(
        self,
        ingested: IngestedBatch,
        rule: BathRuleSpec,
        quarantined_lanes: tuple[str, ...] = (),
    ) -> MaskedBatchBundle:
        """Mask padding/sentinels to zero contribution and compute shifted batch moments."""
        if ingested.rule_version != rule.version_id:
            raise MaskingVersionError(
                f"batch rule_version {ingested.rule_version!r} does not match active {rule.version_id!r}"
            )
        quarantined_set = set(quarantined_lanes)
        masked_slices: list[MaskedMicroBatch] = []
        valid_vectors: list[tuple[float, float, float, float]] = []
        total_valid = 0
        total_padded = 0
        total_sentinels = 0
        quarantined_samples: list[str] = []

        for mb in ingested.micro_batches:
            records: list[MaskedBathRecord] = []
            slice_valid = 0
            slice_pad = 0
            slice_sentinel = 0
            for slot in mb.slots:
                if slot.is_pad or slot.sample is None:
                    slice_pad += 1
                    total_padded += 1
                    records.append(
                        MaskedBathRecord(
                            canonical_key=slot.canonical_key,
                            sample_id=f"pad-{mb.slice_index}-{slot.slot_index}",
                            lane_id="~pad",
                            assay_ts_ms=0,
                            active=False,
                            is_pad=True,
                            is_sentinel=False,
                            sentinel_reason="padding_slot",
                            weight=0.0,
                            features=(0.0, 0.0, 0.0, 0.0),
                            target=0.0,
                            raw_tension_cn=0.0,
                        )
                    )
                    continue

                sample = slot.sample
                reason = detect_sentinel(sample)
                if not reason and sample.lane_id in quarantined_set:
                    reason = "quarantined_spinning_lane"
                    quarantined_samples.append(sample.sample_id)

                if reason:
                    slice_sentinel += 1
                    total_sentinels += 1
                    records.append(
                        MaskedBathRecord(
                            canonical_key=slot.canonical_key,
                            sample_id=sample.sample_id,
                            lane_id=sample.lane_id,
                            assay_ts_ms=sample.assay_ts_ms,
                            active=False,
                            is_pad=False,
                            is_sentinel=True,
                            sentinel_reason=reason,
                            weight=0.0,
                            features=(0.0, 0.0, 0.0, 0.0),
                            target=0.0,
                            raw_tension_cn=0.0,
                        )
                    )
                    continue

                feats = self.scale_features(sample, rule)
                valid_vectors.append(feats)
                slice_valid += 1
                total_valid += 1
                records.append(
                    MaskedBathRecord(
                        canonical_key=slot.canonical_key,
                        sample_id=sample.sample_id,
                        lane_id=sample.lane_id,
                        assay_ts_ms=sample.assay_ts_ms,
                        active=True,
                        is_pad=False,
                        is_sentinel=False,
                        sentinel_reason="",
                        weight=1.0,
                        features=feats,
                        target=sample.break_risk_label,
                        raw_tension_cn=sample.tow_tension_cn,
                    )
                )

            masked_slices.append(
                MaskedMicroBatch(
                    slice_index=mb.slice_index,
                    records=tuple(records),
                    valid_count=slice_valid,
                    pad_count=slice_pad,
                    sentinel_count=slice_sentinel,
                )
            )

        moments = compute_shifted_moments(valid_vectors, min_scale_floor=self._min_scale_floor)
        return MaskedBatchBundle(
            batch_id=ingested.batch_id,
            rule_version=rule.version_id,
            base_revision=ingested.base_revision,
            payload_digest=ingested.payload_digest,
            micro_batches=tuple(masked_slices),
            moment_stats=moments,
            total_valid=total_valid,
            total_padded=total_padded,
            total_sentinels=total_sentinels,
            quarantined_sample_ids=tuple(quarantined_samples),
        )
