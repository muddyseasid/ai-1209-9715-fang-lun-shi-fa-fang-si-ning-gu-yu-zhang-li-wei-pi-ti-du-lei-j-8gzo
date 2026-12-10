"""Gradient accumulation, L2 norm clipping, and decayed step schedule implementation."""

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import math
from typing import Sequence

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec, LedgerSnapshot
from aramid_bath_align.bath_decimal_red.contracts import DecimalGradPartial, ReducedBatchSummary
from aramid_bath_align.draft_grad_accum.contracts import (
    AccumulationVersionError,
    GradAccumBuffer,
    GradStepOutcome,
)


class DraftGradAccumulator:
    """Accumulates unnormalized Decimal gradients before clipped versioned updates."""

    def __init__(self, prec: int = 34) -> None:
        self._prec = prec

    def empty_buffer(self, snapshot: LedgerSnapshot) -> GradAccumBuffer:
        """Create a zero-initialized accumulation buffer bound to a ledger snapshot."""
        dim = len(snapshot.weights)
        return GradAccumBuffer(
            rule_version=snapshot.rule_version,
            base_revision=snapshot.revision,
            micro_batches_seen=0,
            valid_count=0,
            weight_sum=Decimal(0),
            grad_sums=tuple(Decimal(0) for _ in range(dim)),
        )

    def add_partial(
        self,
        buffer: GradAccumBuffer,
        partial: DecimalGradPartial,
    ) -> GradAccumBuffer:
        """Add one micro-batch partial into the unnormalized accumulation buffer."""
        if partial.rule_version != buffer.rule_version or partial.base_revision != buffer.base_revision:
            raise AccumulationVersionError(
                f"partial ({partial.rule_version}, rev={partial.base_revision}) "
                f"incompatible with buffer ({buffer.rule_version}, rev={buffer.base_revision})"
            )
        if len(partial.grad_sums) != len(buffer.grad_sums):
            raise AccumulationVersionError("gradient dimension mismatch in accumulator")

        with localcontext() as ctx:
            ctx.prec = self._prec
            ctx.rounding = ROUND_HALF_EVEN
            next_grads = tuple(a + b for a, b in zip(buffer.grad_sums, partial.grad_sums))
            next_weight = buffer.weight_sum + partial.weight_sum

        return GradAccumBuffer(
            rule_version=buffer.rule_version,
            base_revision=buffer.base_revision,
            micro_batches_seen=buffer.micro_batches_seen + 1,
            valid_count=buffer.valid_count + partial.valid_count,
            weight_sum=next_weight,
            grad_sums=next_grads,
        )

    @staticmethod
    def scheduled_lr(rule: BathRuleSpec, step_index: int) -> float:
        """Compute deterministic inverse-time decayed step size for the given step."""
        return rule.base_lr / (1.0 + max(0, step_index) * max(0.0, rule.lr_decay))

    @staticmethod
    def clip_vector(grad: Sequence[float], clip_norm: float) -> tuple[tuple[float, ...], float, float, bool]:
        """Clip gradient vector by global L2 norm."""
        raw_norm = math.sqrt(sum(g * g for g in grad))
        if raw_norm <= clip_norm or raw_norm == 0.0:
            return tuple(grad), raw_norm, raw_norm, False
        scale = clip_norm / raw_norm
        clipped = tuple(g * scale for g in grad)
        clipped_norm = math.sqrt(sum(g * g for g in clipped))
        return clipped, raw_norm, clipped_norm, True

    def finalize_step(
        self,
        buffer: GradAccumBuffer,
        snapshot: LedgerSnapshot,
    ) -> GradStepOutcome:
        """Normalize accumulated gradients once, apply L2 reg + clipping, and step weights."""
        if buffer.rule_version != snapshot.rule_version or buffer.base_revision != snapshot.revision:
            raise AccumulationVersionError(
                f"buffer ({buffer.rule_version}, rev={buffer.base_revision}) "
                f"cannot apply to snapshot ({snapshot.rule_version}, rev={snapshot.revision})"
            )
        if buffer.weight_sum <= 0 or buffer.valid_count == 0:
            return GradStepOutcome(
                rule_version=snapshot.rule_version,
                base_revision=snapshot.revision,
                applied=False,
                next_step_index=snapshot.step_index,
                effective_lr=self.scheduled_lr(snapshot.rule, snapshot.step_index),
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                l2_param_delta=0.0,
                mean_gradient=tuple(0.0 for _ in snapshot.weights),
                updated_weights=snapshot.weights,
            )

        with localcontext() as ctx:
            ctx.prec = self._prec
            ctx.rounding = ROUND_HALF_EVEN
            mean_data_grad = [float(g / buffer.weight_sum) for g in buffer.grad_sums]

        reg = snapshot.rule.l2_reg
        reg_grad = [g + reg * w for g, w in zip(mean_data_grad, snapshot.weights)]
        clipped_grad, raw_norm, clipped_norm, was_clipped = self.clip_vector(
            reg_grad, snapshot.rule.clip_norm
        )
        eff_lr = self.scheduled_lr(snapshot.rule, snapshot.step_index)
        new_weights = tuple(
            round(w - eff_lr * g, 12) for w, g in zip(snapshot.weights, clipped_grad)
        )
        param_delta = math.sqrt(sum((nw - ow) * (nw - ow) for nw, ow in zip(new_weights, snapshot.weights)))

        return GradStepOutcome(
            rule_version=snapshot.rule_version,
            base_revision=snapshot.revision,
            applied=True,
            next_step_index=snapshot.step_index + 1,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            l2_param_delta=param_delta,
            mean_gradient=tuple(round(g, 12) for g in clipped_grad),
            updated_weights=new_weights,
        )

    def step_from_reduced(
        self,
        reduced: ReducedBatchSummary,
        snapshot: LedgerSnapshot,
    ) -> GradStepOutcome:
        """Convenience single-batch step using a reduced summary."""
        buf = self.empty_buffer(snapshot)
        buf = self.add_partial(buf, reduced.merged_partial)
        return self.finalize_step(buf, snapshot)

    def step_from_partials(
        self,
        partials: Sequence[DecimalGradPartial],
        snapshot: LedgerSnapshot,
    ) -> GradStepOutcome:
        """Accumulate an arbitrary sequence of micro-batch partials and finalize one step."""
        buf = self.empty_buffer(snapshot)
        for partial in partials:
            buf = self.add_partial(buf, partial)
        return self.finalize_step(buf, snapshot)

    def buffer_summary(self, buffer: GradAccumBuffer, snapshot: LedgerSnapshot) -> dict[str, object]:
        """Compute diagnostic norm and clip headroom for a pending accumulation buffer."""
        if buffer.weight_sum <= 0 or buffer.valid_count == 0:
            return {
                "rule_version": buffer.rule_version,
                "base_revision": buffer.base_revision,
                "valid_count": 0,
                "raw_norm": 0.0,
                "clip_headroom": snapshot.rule.clip_norm,
                "effective_lr": self.scheduled_lr(snapshot.rule, snapshot.step_index),
            }
        with localcontext() as ctx:
            ctx.prec = self._prec
            ctx.rounding = ROUND_HALF_EVEN
            mean_g = [float(g / buffer.weight_sum) + snapshot.rule.l2_reg * w for g, w in zip(buffer.grad_sums, snapshot.weights)]
        raw_norm = math.sqrt(sum(g * g for g in mean_g))
        return {
            "rule_version": buffer.rule_version,
            "base_revision": buffer.base_revision,
            "valid_count": buffer.valid_count,
            "raw_norm": round(raw_norm, 12),
            "clip_headroom": round(snapshot.rule.clip_norm - raw_norm, 12),
            "effective_lr": self.scheduled_lr(snapshot.rule, snapshot.step_index),
        }
