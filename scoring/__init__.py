"""SHARE scoring implementations.

The default historical engine remains in :mod:`scoring.rescore_unified`. The
SHARE 2.0 beta candidate path is explicitly available from
:mod:`scoring.share2_candidate`. The conservative production snapshot adapter
is available from :mod:`scoring.normalized_production_snapshot`.
"""

from pathlib import Path

from .normalized_production_snapshot import (
    ADAPTER_NAME,
    ADAPTER_VERSION,
    PLEDGE_VERSION,
    REPOSITORY_IDS,
    adapt_normalized_record,
    adapter_identity,
    not_evaluable_signals,
    score_normalized_record,
    score_normalized_record_compact,
)
from .result_contract import (
    RESULT_CONTRACT_VERSION,
    TERMINAL_STATES,
    ScoreResultContractError,
    validate_canonical_result,
)


__version__ = (
    (Path(__file__).resolve().parents[1] / "VERSION")
    .read_text(encoding="utf-8")
    .strip()
)

__all__ = [
    "ADAPTER_NAME",
    "ADAPTER_VERSION",
    "PLEDGE_VERSION",
    "REPOSITORY_IDS",
    "RESULT_CONTRACT_VERSION",
    "ScoreResultContractError",
    "TERMINAL_STATES",
    "__version__",
    "adapt_normalized_record",
    "adapter_identity",
    "not_evaluable_signals",
    "score_normalized_record",
    "score_normalized_record_compact",
    "validate_canonical_result",
]
