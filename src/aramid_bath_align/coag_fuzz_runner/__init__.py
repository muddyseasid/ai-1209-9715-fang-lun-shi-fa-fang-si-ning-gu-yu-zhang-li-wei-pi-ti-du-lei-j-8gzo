"""Five-way parity verifier, fault-replay suite, and O(N) tracemalloc linear benchmark."""

from aramid_bath_align.coag_fuzz_runner.contracts import (
    FaultReplayReport,
    FiveWayParityReport,
    LinearBenchReport,
)
from aramid_bath_align.coag_fuzz_runner.service import (
    CoagFuzzRunner,
    build_synthetic_bath_records,
)

__all__ = [
    "CoagFuzzRunner",
    "FaultReplayReport",
    "FiveWayParityReport",
    "LinearBenchReport",
    "build_synthetic_bath_records",
]
