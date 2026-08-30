"""Opt-in scorer for the non-live SHARE 2.0 beta candidate contract.

This module aggregates already-measured signal decisions. It deliberately does
not infer decisions from repository records: repository adapters require their
own evidence, provenance, and parity validation.

Input decisions end in one of six terminal states:

* ``True``: the signal is present and earns four points.
* ``False``: the signal is evaluable but absent and earns zero points.
* ``None``: the signal is not evaluable and earns zero points.
* An omitted key: source evidence is missing and earns zero points.
* ``unsupported``, ``not_evaluable``, ``source_missing``, and ``failed`` may be
  named explicitly. Structured decisions may attach evidence receipts.

Views, downloads, citations, derivatives, and mentions are reported outcomes,
not score inputs. Their canonical names and documented count aliases are
normalized. Unknown fields and malformed nested values are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from .result_contract import (
    RESULT_CONTRACT_FILENAME,
    ScoreResultContractError,
    build_canonical_result,
    verify_result_contract_schema,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "contracts" / "share-rubric-2.0.0-beta.1.json"
DEFAULT_RESULT_CONTRACT_PATH = PROJECT_ROOT / "contracts" / RESULT_CONTRACT_FILENAME
# Historical scorers keep the producer identity that created their frozen releases.
# New adapters carry their own version instead of changing these score digests.
IMPLEMENTATION_VERSION = "0.6.0"

EXPECTED_MANIFEST_VERSION = "1.0.0"
EXPECTED_RUBRIC_VERSION = "2.0.0-beta.1"
EXPECTED_STATUS = "validated_candidate"
EXPECTED_MANIFEST_SHA256 = (
    "18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b"
)
EXPECTED_EVALUATION_SIGNAL_ID_SHA256 = (
    "2d71498895ccafbca8bcb80122f165222f9b7baa4809a41cf0903d099a29e012"
)
EXPECTED_SEMANTIC_CONTRACT_SHA256 = (
    "f0560741d2014d541a6a5f322985613e92b5c997d4128145f64c7b915e9438a8"
)
EXPECTED_BUCKETS = tuple("SHARE")
EXPECTED_DENOMINATOR = 25
EXPECTED_POINTS_PER_SIGNAL = 4
EXPECTED_REPORTED_UNSCORED = (
    "views",
    "downloads",
    "citations",
    "derivatives",
    "mentions",
)


class CandidateContractError(ValueError):
    """The pinned beta manifest is missing, malformed, or has moved."""


class CandidateInputError(ValueError):
    """Signal decisions do not satisfy the candidate scoring boundary."""


def _signal_id_fingerprint(signal_ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(signal_ids), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _manifest_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bucket in manifest["contract"]["buckets"]:
        for signal in bucket["signals"]:
            rows.append(
                {
                    "bucket_id": bucket["id"],
                    "bucket_name": bucket["name"],
                    **signal,
                }
            )
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CandidateContractError(message)


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    try:
        contract = manifest["contract"]
        fingerprints = manifest["fingerprints"]
        versions = manifest["versions"]
        buckets = contract["buckets"]
    except (KeyError, TypeError) as exc:
        raise CandidateContractError(
            f"candidate manifest is missing required structure: {exc}"
        ) from exc

    _require(
        manifest.get("manifest_version") == EXPECTED_MANIFEST_VERSION,
        f"manifest version moved; expected {EXPECTED_MANIFEST_VERSION}",
    )
    _require(
        contract.get("version") == EXPECTED_RUBRIC_VERSION,
        f"rubric version moved; expected {EXPECTED_RUBRIC_VERSION}",
    )
    _require(
        versions.get("rubric") == EXPECTED_RUBRIC_VERSION,
        "versions.rubric does not match contract.version",
    )
    _require(
        contract.get("status") == EXPECTED_STATUS,
        f"rubric status moved; expected {EXPECTED_STATUS}",
    )
    _require(
        contract.get("adopted") is False and contract.get("live") is False,
        "this scorer only accepts the non-adopted, non-live beta candidate",
    )
    _require(
        contract.get("score_range") == [0, 100],
        "score range moved; expected [0, 100]",
    )
    _require(
        contract.get("denominator") == EXPECTED_DENOMINATOR,
        f"denominator moved; expected {EXPECTED_DENOMINATOR}",
    )
    _require(
        contract.get("points_per_signal") == EXPECTED_POINTS_PER_SIGNAL,
        f"points per signal moved; expected {EXPECTED_POINTS_PER_SIGNAL}",
    )
    _require(
        contract.get("unsupported_signal_scores") == 0
        and contract.get("non_evaluable_signal_scores") == 0,
        "unsupported and non-evaluable signals must score zero",
    )
    _require(
        tuple(contract.get("reported_unscored", ())) == EXPECTED_REPORTED_UNSCORED,
        "reported outcome fields moved",
    )

    bucket_ids = tuple(bucket.get("id") for bucket in buckets)
    _require(
        bucket_ids == EXPECTED_BUCKETS,
        f"bucket contract moved; expected {EXPECTED_BUCKETS}, got {bucket_ids}",
    )

    rows = _manifest_rows(manifest)
    signal_ids = [row["id"] for row in rows]
    expected_ids = [
        f"{bucket_id}{number}"
        for bucket_id in EXPECTED_BUCKETS
        for number in range(1, 6)
    ]
    _require(signal_ids == expected_ids, "signal identifiers or order moved")
    _require(len(set(signal_ids)) == EXPECTED_DENOMINATOR, "signal IDs repeat")
    for bucket in buckets:
        _require(
            len(bucket.get("signals", ())) == 5,
            f"bucket {bucket.get('id')} must contain exactly five signals",
        )

    expected_fingerprint = fingerprints.get("evaluation_signal_id_sha256")
    _require(
        expected_fingerprint == EXPECTED_EVALUATION_SIGNAL_ID_SHA256,
        "evaluation_signal_id_sha256 moved",
    )
    _require(
        _signal_id_fingerprint(signal_ids) == EXPECTED_EVALUATION_SIGNAL_ID_SHA256,
        "signal IDs do not match evaluation_signal_id_sha256",
    )
    _require(
        fingerprints.get("semantic_contract_sha256")
        == EXPECTED_SEMANTIC_CONTRACT_SHA256,
        "semantic_contract_sha256 moved",
    )


def load_candidate_manifest(
    path: Optional[Union[Path, str]] = None,
) -> dict[str, Any]:
    """Load and validate the exact vendored SHARE 2.0 beta manifest."""

    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    try:
        payload = manifest_path.read_bytes()
        manifest = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CandidateContractError(
            f"cannot load candidate manifest at {manifest_path}: {exc}"
        ) from exc
    _validate_manifest(manifest)
    _require(
        hashlib.sha256(payload).hexdigest() == EXPECTED_MANIFEST_SHA256,
        "candidate manifest bytes moved from the pinned canonical rendering",
    )
    return manifest


def candidate_signal_ids(
    manifest: Optional[Mapping[str, Any]] = None,
) -> tuple[str, ...]:
    """Return the exact 25 signal IDs in contract order."""

    document = dict(manifest) if manifest is not None else load_candidate_manifest()
    _validate_manifest(document)
    return tuple(row["id"] for row in _manifest_rows(document))


@lru_cache(maxsize=1)
def load_result_contract_schema() -> dict[str, Any]:
    """Load and verify the exact canonical score-result JSON Schema."""

    try:
        payload = DEFAULT_RESULT_CONTRACT_PATH.read_bytes()
    except OSError as exc:
        raise CandidateContractError(
            f"cannot load result contract at {DEFAULT_RESULT_CONTRACT_PATH}: {exc}"
        ) from exc
    try:
        return verify_result_contract_schema(payload)
    except ScoreResultContractError as exc:
        raise CandidateContractError(str(exc)) from exc


def score_candidate_signals(
    decisions: Mapping[str, Any],
    *,
    manifest_path: Optional[Union[Path, str]] = None,
    record_id: Optional[str] = None,
    repository_id: Optional[str] = None,
    reported_unscored: Optional[Mapping[str, Optional[int]]] = None,
) -> dict[str, Any]:
    """Score caller-measured decisions under the pinned beta contract.

    The historical flat signal mapping remains supported. A caller may also
    pass the strict record envelope directly or supply record identity and
    reported outcomes through keyword arguments. Reported outcomes are
    normalized but never affect the score.
    """

    if not isinstance(decisions, Mapping):
        raise CandidateInputError("decisions must be a mapping")

    manifest = load_candidate_manifest(manifest_path)
    load_result_contract_schema()

    payload: Mapping[str, Any] = decisions
    if (
        record_id is not None
        or repository_id is not None
        or reported_unscored is not None
    ):
        if "signals" in decisions:
            raise CandidateInputError(
                "record identity or reported outcomes cannot be supplied twice"
            )
        payload = {
            "record_id": record_id,
            "repository_id": repository_id,
            "signals": dict(decisions),
            "reported_unscored": dict(reported_unscored or {}),
        }

    try:
        return build_canonical_result(
            payload,
            manifest=manifest,
            producer_name="share-implementation",
            producer_version=IMPLEMENTATION_VERSION,
        )
    except ScoreResultContractError as exc:
        raise CandidateInputError(str(exc)) from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score a flat SHARE 2.0 decision mapping or strict per-record JSON "
            "envelope. This does not derive decisions from raw records."
        )
    )
    parser.add_argument(
        "decisions",
        type=Path,
        help="JSON file containing signal decisions or a per-record envelope",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
        result = score_candidate_signals(decisions)
    except (
        OSError,
        json.JSONDecodeError,
        CandidateContractError,
        CandidateInputError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
