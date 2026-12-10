"""Exact Decimal canonical-key accumulator for aramid bath gradients and lane residuals."""

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import math
from typing import Iterable, Sequence

from aramid_bath_align.aramid_rule_wal.contracts import LedgerSnapshot
from aramid_bath_align.bath_decimal_red.contracts import (
    DecimalGradPartial,
    LaneResidualSummary,
    ReducedBatchSummary,
    ReductionVersionError,
)
from aramid_bath_align.tow_pad_masker.contracts import MaskedBatchBundle, MaskedBathRecord


def exact_decimal_sum(values: Iterable[float | int | str | Decimal], prec: int = 34) -> Decimal:
    """Sum numeric values in sorted high-precision Decimal to prevent offset cancellation."""
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_HALF_EVEN
        items = [v if isinstance(v, Decimal) else Decimal(str(v)) for v in values]
        items.sort(key=lambda x: (abs(x), x))
        total = Decimal(0)
        for item in items:
            total += item
        return total


def _sigmoid_float(z: float) -> float:
    if z >= 0.0:
        if z > 45.0:
            return 1.0
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    if z < -45.0:
        return 0.0
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


class BathDecimalReducer:
    """Performs order-invariant Decimal reduction over masked bath records."""

    def __init__(self, prec: int = 34) -> None:
        self._prec = prec

    def accumulate_slice(
        self,
        records: Sequence[MaskedBathRecord],
        weights: Sequence[float],
        rule_version: str,
        base_revision: int,
    ) -> DecimalGradPartial:
        dim = len(weights)
        ordered = sorted(
            (r for r in records if r.active and not r.is_pad and not r.is_sentinel and r.weight > 0.0),
            key=lambda r: r.canonical_key,
        )
        with localcontext() as ctx:
            ctx.prec = self._prec
            ctx.rounding = ROUND_HALF_EVEN
            dec_weights = [Decimal(str(w)) for w in weights]
            grad_acc = [Decimal(0) for _ in range(dim)]
            weight_sum = Decimal(0)
            loss_sum = Decimal(0)
            pred_sum = Decimal(0)
            lanes: set[str] = set()

            for rec in ordered:
                if len(rec.features) != dim:
                    raise ReductionVersionError(
                        f"feature dimension {len(rec.features)} != weights dimension {dim}"
                    )
                dec_feats = [Decimal(str(x)) for x in rec.features]
                logit = float(sum((w * x for w, x in zip(dec_weights, dec_feats)), Decimal(0)))
                prob = Decimal(str(round(_sigmoid_float(logit), 15)))
                target_dec = Decimal(str(rec.target))
                err = prob - target_dec
                sample_w = Decimal(str(rec.weight))

                eps = 1e-12
                p_clamped = min(max(float(prob), eps), 1.0 - eps)
                loss_val = -(rec.target * math.log(p_clamped) + (1.0 - rec.target) * math.log(1.0 - p_clamped))

                for idx in range(dim):
                    grad_acc[idx] += sample_w * err * dec_feats[idx]
                weight_sum += sample_w
                loss_sum += sample_w * Decimal(str(round(loss_val, 15)))
                pred_sum += sample_w * prob
                lanes.add(rec.lane_id)

            return DecimalGradPartial(
                rule_version=rule_version,
                base_revision=base_revision,
                valid_count=len(ordered),
                weight_sum=weight_sum,
                grad_sums=tuple(grad_acc),
                loss_sum=loss_sum,
                pred_sum=pred_sum,
                lane_keys=tuple(sorted(lanes)),
            )

    def merge_partials(self, partials: Sequence[DecimalGradPartial]) -> DecimalGradPartial:
        """Merge micro-batch or lane-shard partials canonically in Decimal."""
        if not partials:
            raise ReductionVersionError("cannot merge empty partial sequence")
        rule_version = partials[0].rule_version
        base_revision = partials[0].base_revision
        dim = len(partials[0].grad_sums)
        with localcontext() as ctx:
            ctx.prec = self._prec
            ctx.rounding = ROUND_HALF_EVEN
            grad_acc = [Decimal(0) for _ in range(dim)]
            weight_sum = Decimal(0)
            loss_sum = Decimal(0)
            pred_sum = Decimal(0)
            valid_count = 0
            lanes: set[str] = set()

            ordered = sorted(
                partials,
                key=lambda p: (p.lane_keys, p.valid_count, str(p.weight_sum)),
            )
            for part in ordered:
                if part.rule_version != rule_version or part.base_revision != base_revision:
                    raise ReductionVersionError("partial rule_version or base_revision mismatch")
                if len(part.grad_sums) != dim:
                    raise ReductionVersionError("partial gradient dimension mismatch")
                valid_count += part.valid_count
                weight_sum += part.weight_sum
                loss_sum += part.loss_sum
                pred_sum += part.pred_sum
                lanes.update(part.lane_keys)
                for idx in range(dim):
                    grad_acc[idx] += part.grad_sums[idx]

            return DecimalGradPartial(
                rule_version=rule_version,
                base_revision=base_revision,
                valid_count=valid_count,
                weight_sum=weight_sum,
                grad_sums=tuple(grad_acc),
                loss_sum=loss_sum,
                pred_sum=pred_sum,
                lane_keys=tuple(sorted(lanes)),
            )

    def reduce_bundle(
        self,
        bundle: MaskedBatchBundle,
        snapshot: LedgerSnapshot,
    ) -> ReducedBatchSummary:
        """Reduce a masked batch bundle into canonical Decimal gradients and lane summaries."""
        if bundle.rule_version != snapshot.rule_version or bundle.base_revision != snapshot.revision:
            raise ReductionVersionError(
                f"bundle ({bundle.rule_version}, rev={bundle.base_revision}) "
                f"diverged from snapshot ({snapshot.rule_version}, rev={snapshot.revision})"
            )

        all_active: list[MaskedBathRecord] = []
        for mb in bundle.micro_batches:
            for rec in mb.records:
                if rec.active and not rec.is_pad and not rec.is_sentinel and rec.weight > 0.0:
                    all_active.append(rec)
        all_active.sort(key=lambda r: r.canonical_key)

        partials: list[DecimalGradPartial] = []
        if all_active:
            for mb in bundle.micro_batches:
                partials.append(
                    self.accumulate_slice(
                        mb.records,
                        snapshot.weights,
                        bundle.rule_version,
                        bundle.base_revision,
                    )
                )
            merged = self.merge_partials(partials)
        else:
            dim = len(snapshot.weights)
            merged = DecimalGradPartial(
                rule_version=bundle.rule_version,
                base_revision=bundle.base_revision,
                valid_count=0,
                weight_sum=Decimal(0),
                grad_sums=tuple(Decimal(0) for _ in range(dim)),
                loss_sum=Decimal(0),
                pred_sum=Decimal(0),
                lane_keys=(),
            )

        lane_buckets: dict[str, list[MaskedBathRecord]] = {}
        for rec in all_active:
            lane_buckets.setdefault(rec.lane_id, []).append(rec)

        tension_mean = bundle.moment_stats.means[1] if len(bundle.moment_stats.means) > 1 else 0.0
        tension_std = bundle.moment_stats.stds[1] if len(bundle.moment_stats.stds) > 1 else 1.0
        lane_summaries: list[LaneResidualSummary] = []
        for lane_id in sorted(lane_buckets):
            recs = lane_buckets[lane_id]
            abs_res: list[float] = []
            risks: list[float] = []
            max_z = 0.0
            for rec in recs:
                logit = sum(w * x for w, x in zip(snapshot.weights, rec.features))
                prob = _sigmoid_float(logit)
                abs_res.append(abs(prob - rec.target))
                risks.append(prob)
                z_val = abs(rec.features[1] - tension_mean) / max(tension_std, 1e-6)
                if z_val > max_z:
                    max_z = z_val
            lane_summaries.append(
                LaneResidualSummary(
                    lane_id=lane_id,
                    sample_count=len(recs),
                    mean_abs_residual=sum(abs_res) / len(abs_res),
                    max_abs_residual=max(abs_res),
                    mean_risk_score=sum(risks) / len(risks),
                    max_tension_z=max_z,
                )
            )

        mean_loss = float(merged.loss_sum / merged.weight_sum) if merged.weight_sum > 0 else 0.0
        mean_risk = float(merged.pred_sum / merged.weight_sum) if merged.weight_sum > 0 else 0.0
        digest_src = "|".join(
            [bundle.rule_version, str(bundle.base_revision), str(merged.weight_sum)]
            + [f"{g:.18f}" for g in merged.grad_sums]
        )
        checksum = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]

        return ReducedBatchSummary(
            batch_id=bundle.batch_id,
            rule_version=bundle.rule_version,
            base_revision=bundle.base_revision,
            payload_digest=bundle.payload_digest,
            merged_partial=merged,
            lane_summaries=tuple(lane_summaries),
            mean_loss=mean_loss,
            mean_risk_score=mean_risk,
            canonical_checksum=checksum,
        )
