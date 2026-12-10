"""Shadow rule trials: batch-entry advisory risk scoring and evidence-based takeover."""

from aramid_bath_align.aramid_shadow_trial.contracts import (
    PromotionDecision,
    ShadowTrialOutcome,
    TakeoverResult,
    TrialEvidence,
    TrialPolicy,
    TrialStatus,
)
from aramid_bath_align.aramid_shadow_trial.service import ShadowTrialEvaluator, shadow_bath_action

__all__ = [
    "PromotionDecision",
    "ShadowTrialEvaluator",
    "ShadowTrialOutcome",
    "TakeoverResult",
    "TrialEvidence",
    "TrialPolicy",
    "TrialStatus",
    "shadow_bath_action",
]
