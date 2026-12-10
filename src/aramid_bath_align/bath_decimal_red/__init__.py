"""Decimal canonical-key exact accumulator across bath lanes and micro-batches."""

from aramid_bath_align.bath_decimal_red.contracts import (
    DecimalGradPartial,
    LaneResidualSummary,
    ReducedBatchSummary,
    ReductionVersionError,
)
from aramid_bath_align.bath_decimal_red.service import (
    BathDecimalReducer,
    exact_decimal_sum,
)

__all__ = [
    "BathDecimalReducer",
    "DecimalGradPartial",
    "LaneResidualSummary",
    "ReducedBatchSummary",
    "ReductionVersionError",
    "exact_decimal_sum",
]
