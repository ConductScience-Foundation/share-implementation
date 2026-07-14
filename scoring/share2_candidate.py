"""Opt-in scorer for the non-live SHARE 2.0 beta candidate contract.

This module aggregates already-measured signal decisions. It deliberately does
not infer decisions from repository records: repository adapters require their
own evidence, provenance, and parity validation.

Input decisions are tri-state:

* ``True``: the signal is present and earns four points.
* ``False``: the signal is evaluable but absent and earns zero points.
* ``None`` or a missing key: the signal is unsupported or not evaluable and
  earns zero points without shrinking the fixed denominator of 25.

Views, downloads, citations, derivatives, and mentions are reported outcomes,
not score inputs. Unknown or outcome keys are rejected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "contracts" / "share-rubric-2.0.0-beta.1.json"
)
IMPLEMENTATION_VERSION = (
    PROJECT_ROOT / "VERSION"
).read_text(encoding="utf-8").strip()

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
        tuple(contract.get("reported_unscored", ()))
        == EXPECTED_REPORTED_UNSCORED,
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


def _decision_state(value: Optional[bool]) -> str:
    if value is True:
        return "present"
    if value is False:
        return "absent"
    return "unsupported_or_not_evaluable"


def score_candidate_signals(
    decisions: Mapping[str, Optional[bool]],
    *,
    manifest_path: Optional[Union[Path, str]] = None,
) -> dict[str, Any]:
    """Score caller-measured decisions under the pinned beta contract.

    This function never reads raw repository records or outcome values. It
    accepts only the exact candidate signal IDs and ``True``/``False``/``None``
    decisions.
    """

    if not isinstance(decisions, Mapping):
        raise CandidateInputError("decisions must be a mapping of signal ID to tri-state value")

    manifest = load_candidate_manifest(manifest_path)
    contract = manifest["contract"]
    rows = _manifest_rows(manifest)
    signal_ids = {row["id"] for row in rows}
    outcomes = {name.casefold() for name in contract["reported_unscored"]}

    for signal_id, value in decisions.items():
        if not isinstance(signal_id, str):
            raise CandidateInputError("signal IDs must be strings")
        if signal_id.casefold() in outcomes:
            raise CandidateInputError(
                f"{signal_id!r} is a reported outcome and is excluded from SHARE 2.0 scoring"
            )
        if signal_id not in signal_ids:
            raise CandidateInputError(f"unknown SHARE 2.0 candidate signal ID: {signal_id}")
        if value is not True and value is not False and value is not None:
            raise CandidateInputError(
                f"{signal_id} must be True, False, or None; got {value!r}"
            )

    counts = {
        "present": 0,
        "absent": 0,
        "unsupported_or_not_evaluable": 0,
    }
    bucket_results: dict[str, dict[str, Any]] = {}
    signal_results: list[dict[str, Any]] = []

    for row in rows:
        signal_id = row["id"]
        value = decisions.get(signal_id)
        state = _decision_state(value)
        points = EXPECTED_POINTS_PER_SIGNAL if value is True else 0
        counts[state] += 1

        bucket = bucket_results.setdefault(
            row["bucket_id"],
            {
                "name": row["bucket_name"],
                "score": 0,
                "max_score": 20,
                "present": 0,
                "absent": 0,
                "unsupported_or_not_evaluable": 0,
            },
        )
        bucket["score"] += points
        bucket[state] += 1
        signal_results.append(
            {
                "id": signal_id,
                "name": row["name"],
                "bucket": row["bucket_id"],
                "state": state,
                "points": points,
            }
        )

    score = round(
        100.0 * counts["present"] / EXPECTED_DENOMINATOR,
        2,
    )
    return {
        "score_kind": "share_2_candidate",
        "share_score": score,
        "implementation_version": IMPLEMENTATION_VERSION,
        "rubric_version": contract["version"],
        "rubric_status": contract["status"],
        "adopted": contract["adopted"],
        "live": contract["live"],
        "manifest_version": manifest["manifest_version"],
        "manifest_file": DEFAULT_MANIFEST_PATH.name,
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "fingerprints": dict(manifest["fingerprints"]),
        "denominator": EXPECTED_DENOMINATOR,
        "points_per_signal": EXPECTED_POINTS_PER_SIGNAL,
        "signals_total": EXPECTED_DENOMINATOR,
        "signals_present": counts["present"],
        "signals_absent": counts["absent"],
        "signals_unsupported_or_not_evaluable": counts[
            "unsupported_or_not_evaluable"
        ],
        "per_bucket": bucket_results,
        "signal_results": signal_results,
        "reported_unscored": list(contract["reported_unscored"]),
        "source": dict(manifest["source"]),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Score an explicit JSON mapping of SHARE 2.0 beta signal IDs to "
            "true, false, or null. This does not derive decisions from raw records."
        )
    )
    parser.add_argument("decisions", type=Path, help="JSON file containing the 25 signal decisions")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
        result = score_candidate_signals(decisions)
    except (OSError, json.JSONDecodeError, CandidateContractError, CandidateInputError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
