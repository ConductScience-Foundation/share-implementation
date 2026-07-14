"""Canonical SHARE 2.0 per-record score result semantics.

This module is intentionally dependency-free so the framework package and the
standalone implementation can enforce the same contract without a runtime
dependency between repositories.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Optional, Sequence


RESULT_CONTRACT_NAME = "share-score-result"
RESULT_CONTRACT_VERSION = "1.0.0"
RESULT_CONTRACT_FILENAME = "share-score-result-1.0.0.json"
RESULT_CONTRACT_FILE_SHA256 = (
    "15511852313787f6015fecdcc2a009353d9ce4015cb794d3b631595367a78b3e"
)
RUBRIC_MANIFEST_SHA256 = (
    "18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b"
)
TERMINAL_STATES = (
    "present",
    "absent",
    "unsupported",
    "not_evaluable",
    "source_missing",
    "failed",
)
EVIDENCE_KINDS = (
    "source_field",
    "source_file",
    "api_response",
    "detector",
    "policy",
    "error",
    "other",
)
OUTCOME_ALIASES = {
    "views": ("views", "view_count"),
    "downloads": ("downloads", "download_count"),
    "citations": ("citations", "citation_count"),
    "derivatives": ("derivatives", "derivative_count", "derived_count"),
    "mentions": ("mentions", "mention_count"),
}
_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ScoreResultContractError(ValueError):
    """Input or output does not satisfy the canonical score-result contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScoreResultContractError(message)


def _require_exact_keys(
    value: Mapping[str, Any],
    expected: Sequence[str],
    path: str,
) -> None:
    expected_set = set(expected)
    actual_set = set(value)
    unknown = sorted(actual_set - expected_set)
    missing = sorted(expected_set - actual_set)
    if unknown:
        raise ScoreResultContractError(
            f"{path} contains unknown field(s): {', '.join(unknown)}"
        )
    if missing:
        raise ScoreResultContractError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )


def verify_result_contract_schema(payload: bytes) -> dict[str, Any]:
    """Verify and parse the exact canonical JSON Schema artifact."""

    digest = hashlib.sha256(payload).hexdigest()
    _require(
        digest == RESULT_CONTRACT_FILE_SHA256,
        "score-result schema bytes moved from the pinned 1.0.0 contract",
    )
    try:
        schema = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScoreResultContractError(
            f"score-result schema is not valid UTF-8 JSON: {exc}"
        ) from exc
    _require(
        schema.get("x-result-contract-version") == RESULT_CONTRACT_VERSION,
        "score-result schema version moved",
    )
    _require(
        schema.get("additionalProperties") is False,
        "score-result schema must fail closed on unknown fields",
    )
    return schema


def _normalize_identifier(value: Any, field: str) -> Optional[str]:
    if value is None:
        return None
    _require(
        isinstance(value, str) and bool(value.strip()),
        f"{field} must be a non-empty string or null",
    )
    return value


def _normalize_evidence_receipt(value: Any, path: str) -> dict[str, Any]:
    _require(isinstance(value, Mapping), f"{path} must be an object")
    allowed = ("kind", "source", "locator", "observed_at", "sha256", "note")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ScoreResultContractError(
            f"{path} contains unknown field(s): {', '.join(unknown)}"
        )
    for required in ("kind", "source"):
        _require(required in value, f"{path} is missing required field {required}")

    kind = value["kind"]
    _require(kind in EVIDENCE_KINDS, f"{path}.kind is not recognized")
    source = value["source"]
    _require(
        isinstance(source, str) and bool(source.strip()),
        f"{path}.source must be a non-empty string",
    )

    normalized = {
        "kind": kind,
        "source": source,
        "locator": _normalize_identifier(value.get("locator"), f"{path}.locator"),
        "observed_at": _normalize_identifier(
            value.get("observed_at"), f"{path}.observed_at"
        ),
        "sha256": value.get("sha256"),
        "note": _normalize_identifier(value.get("note"), f"{path}.note"),
    }
    digest = normalized["sha256"]
    _require(
        digest is None or (isinstance(digest, str) and _SHA256_RE.fullmatch(digest)),
        f"{path}.sha256 must be a lowercase SHA-256 digest or null",
    )
    return normalized


def _normalize_signal_decision(value: Any, signal_id: str) -> dict[str, Any]:
    if value is True:
        return {"state": "present", "evidence": []}
    if value is False:
        return {"state": "absent", "evidence": []}
    if value is None:
        return {"state": "not_evaluable", "evidence": []}
    if isinstance(value, str):
        _require(
            value in TERMINAL_STATES,
            f"{signal_id} has invalid terminal state {value!r}",
        )
        return {"state": value, "evidence": []}
    _require(
        isinstance(value, Mapping),
        f"{signal_id} must be a boolean, null, terminal-state string, or decision object",
    )
    allowed = {"state", "evidence"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ScoreResultContractError(
            f"{signal_id} contains unknown field(s): {', '.join(unknown)}"
        )
    _require("state" in value, f"{signal_id} decision is missing required field state")
    state = value["state"]
    _require(
        isinstance(state, str) and state in TERMINAL_STATES,
        f"{signal_id}.state has invalid terminal state {state!r}",
    )
    evidence = value.get("evidence", [])
    _require(
        isinstance(evidence, list),
        f"{signal_id}.evidence must be an array",
    )
    return {
        "state": state,
        "evidence": [
            _normalize_evidence_receipt(receipt, f"{signal_id}.evidence[{index}]")
            for index, receipt in enumerate(evidence)
        ],
    }


def _normalize_outcomes(value: Any) -> dict[str, Optional[int]]:
    _require(isinstance(value, Mapping), "reported_unscored must be an object")
    alias_to_canonical = {
        alias: canonical
        for canonical, aliases in OUTCOME_ALIASES.items()
        for alias in aliases
    }
    unknown = sorted(
        str(key)
        for key in value
        if not isinstance(key, str) or key not in alias_to_canonical
    )
    if unknown:
        raise ScoreResultContractError(
            "reported_unscored contains unknown field(s): " + ", ".join(unknown)
        )

    normalized: dict[str, Optional[int]] = {
        canonical: None for canonical in OUTCOME_ALIASES
    }
    seen: dict[str, tuple[str, Optional[int]]] = {}
    for alias, count in value.items():
        _require(
            count is None
            or (isinstance(count, int) and not isinstance(count, bool) and count >= 0),
            f"reported outcome {alias} must be a non-negative integer or null",
        )
        canonical = alias_to_canonical[alias]
        if canonical in seen and seen[canonical][1] != count:
            previous_alias, previous_value = seen[canonical]
            raise ScoreResultContractError(
                f"conflicting aliases for {canonical}: "
                f"{previous_alias}={previous_value!r}, {alias}={count!r}"
            )
        seen[canonical] = (alias, count)
        normalized[canonical] = count
    return normalized


def _manifest_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bucket in manifest["contract"]["buckets"]:
        for signal in bucket["signals"]:
            rows.append(
                {
                    "id": signal["id"],
                    "name": signal["name"],
                    "bucket": bucket["id"],
                    "bucket_name": bucket["name"],
                }
            )
    return rows


def normalize_candidate_input(
    payload: Mapping[str, Any],
    *,
    signal_ids: Sequence[str],
) -> dict[str, Any]:
    """Normalize the strict flat or envelope candidate input form."""

    _require(isinstance(payload, Mapping), "candidate input must be an object")
    signal_set = set(signal_ids)

    if "signals" in payload:
        allowed = {"record_id", "repository_id", "signals", "reported_unscored"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ScoreResultContractError(
                "candidate envelope contains unknown field(s): " + ", ".join(unknown)
            )
        decisions = payload["signals"]
        _require(isinstance(decisions, Mapping), "signals must be an object")
        outcomes = _normalize_outcomes(payload.get("reported_unscored", {}))
        record_id = _normalize_identifier(payload.get("record_id"), "record_id")
        repository_id = _normalize_identifier(
            payload.get("repository_id"), "repository_id"
        )
    else:
        alias_names = {
            alias for aliases in OUTCOME_ALIASES.values() for alias in aliases
        }
        unknown = sorted(
            str(key)
            for key in payload
            if not isinstance(key, str)
            or (key not in signal_set and key not in alias_names)
        )
        if unknown:
            raise ScoreResultContractError(
                "candidate input contains unknown field(s): " + ", ".join(unknown)
            )
        decisions = {key: value for key, value in payload.items() if key in signal_set}
        outcome_values = {
            key: value for key, value in payload.items() if key in alias_names
        }
        outcomes = _normalize_outcomes(outcome_values)
        record_id = None
        repository_id = None

    unknown_signals = sorted(
        str(key)
        for key in decisions
        if not isinstance(key, str) or key not in signal_set
    )
    if unknown_signals:
        raise ScoreResultContractError(
            "signals contains unknown field(s): " + ", ".join(unknown_signals)
        )

    normalized_signals = {
        signal_id: (
            _normalize_signal_decision(decisions[signal_id], signal_id)
            if signal_id in decisions
            else {"state": "source_missing", "evidence": []}
        )
        for signal_id in signal_ids
    }
    return {
        "record_id": record_id,
        "repository_id": repository_id,
        "signals": normalized_signals,
        "reported_unscored": outcomes,
    }


def build_canonical_result(
    payload: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
    producer_name: str,
    producer_version: str,
) -> dict[str, Any]:
    """Build and validate one canonical per-record candidate result."""

    rows = _manifest_rows(manifest)
    signal_ids = [row["id"] for row in rows]
    normalized = normalize_candidate_input(payload, signal_ids=signal_ids)
    contract = manifest["contract"]
    fingerprints = manifest["fingerprints"]
    versions = manifest["versions"]

    state_counts = {state: 0 for state in TERMINAL_STATES}
    per_bucket: dict[str, dict[str, Any]] = {
        bucket["id"]: {
            "name": bucket["name"],
            "score": 0.0,
            "max_score": 20,
            "state_counts": {state: 0 for state in TERMINAL_STATES},
        }
        for bucket in contract["buckets"]
    }
    signals: list[dict[str, Any]] = []

    for row in rows:
        decision = normalized["signals"][row["id"]]
        state = decision["state"]
        points = contract["points_per_signal"] if state == "present" else 0
        state_counts[state] += 1
        bucket = per_bucket[row["bucket"]]
        bucket["score"] += float(points)
        bucket["state_counts"][state] += 1
        signals.append(
            {
                "id": row["id"],
                "name": row["name"],
                "bucket": row["bucket"],
                "state": state,
                "points": points,
                "evidence": decision["evidence"],
            }
        )

    result = {
        "result_contract": {
            "name": RESULT_CONTRACT_NAME,
            "version": RESULT_CONTRACT_VERSION,
            "schema_sha256": RESULT_CONTRACT_FILE_SHA256,
        },
        "score_kind": "share_2_candidate",
        "record": {
            "id": normalized["record_id"],
            "repository_id": normalized["repository_id"],
        },
        "producer": {
            "name": producer_name,
            "version": producer_version,
        },
        "rubric": {
            "version": contract["version"],
            "status": contract["status"],
            "adopted": contract["adopted"],
            "live": contract["live"],
            "manifest_version": manifest["manifest_version"],
            "manifest_sha256": RUBRIC_MANIFEST_SHA256,
            "semantic_contract_sha256": fingerprints["semantic_contract_sha256"],
            "evaluation_signal_id_sha256": fingerprints["evaluation_signal_id_sha256"],
            "prose_specification_version": versions["prose_specification"],
            "validation_suite_version": versions["validation_suite"],
        },
        "scoring": {
            "denominator": contract["denominator"],
            "points_per_signal": contract["points_per_signal"],
            "share_score": float(
                contract["points_per_signal"] * state_counts["present"]
            ),
            "state_counts": state_counts,
            "per_bucket": per_bucket,
        },
        "signals": signals,
        "reported_unscored": normalized["reported_unscored"],
    }
    validate_canonical_result(result, manifest=manifest)
    return result


def validate_canonical_result(
    result: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
) -> None:
    """Validate result structure, identity, states, evidence, and score math."""

    _require(isinstance(result, Mapping), "score result must be an object")
    _require_exact_keys(
        result,
        (
            "result_contract",
            "score_kind",
            "record",
            "producer",
            "rubric",
            "scoring",
            "signals",
            "reported_unscored",
        ),
        "result",
    )

    result_contract = result["result_contract"]
    _require(isinstance(result_contract, Mapping), "result_contract must be an object")
    _require_exact_keys(
        result_contract, ("name", "version", "schema_sha256"), "result_contract"
    )
    _require(
        result_contract
        == {
            "name": RESULT_CONTRACT_NAME,
            "version": RESULT_CONTRACT_VERSION,
            "schema_sha256": RESULT_CONTRACT_FILE_SHA256,
        },
        "result_contract identity does not match the pinned contract",
    )
    _require(result["score_kind"] == "share_2_candidate", "score_kind moved")

    record = result["record"]
    _require(isinstance(record, Mapping), "record must be an object")
    _require_exact_keys(record, ("id", "repository_id"), "record")
    _normalize_identifier(record["id"], "record.id")
    _normalize_identifier(record["repository_id"], "record.repository_id")

    producer = result["producer"]
    _require(isinstance(producer, Mapping), "producer must be an object")
    _require_exact_keys(producer, ("name", "version"), "producer")
    _require(
        isinstance(producer["name"], str) and bool(producer["name"].strip()),
        "producer.name must be a non-empty string",
    )
    _require(
        isinstance(producer["version"], str)
        and _SEMVER_RE.fullmatch(producer["version"]) is not None,
        "producer.version must be Semantic Versioning",
    )

    contract = manifest["contract"]
    fingerprints = manifest["fingerprints"]
    versions = manifest["versions"]
    expected_rubric = {
        "version": contract["version"],
        "status": contract["status"],
        "adopted": contract["adopted"],
        "live": contract["live"],
        "manifest_version": manifest["manifest_version"],
        "manifest_sha256": RUBRIC_MANIFEST_SHA256,
        "semantic_contract_sha256": fingerprints["semantic_contract_sha256"],
        "evaluation_signal_id_sha256": fingerprints["evaluation_signal_id_sha256"],
        "prose_specification_version": versions["prose_specification"],
        "validation_suite_version": versions["validation_suite"],
    }
    rubric = result["rubric"]
    _require(isinstance(rubric, Mapping), "rubric must be an object")
    _require_exact_keys(rubric, tuple(expected_rubric), "rubric")
    _require(dict(rubric) == expected_rubric, "rubric identity does not match manifest")

    rows = _manifest_rows(manifest)
    signals = result["signals"]
    _require(isinstance(signals, list), "signals must be an array")
    _require(len(signals) == len(rows) == 25, "signals must contain exactly 25 rows")

    expected_state_counts = {state: 0 for state in TERMINAL_STATES}
    expected_bucket_results: dict[str, dict[str, Any]] = {
        bucket["id"]: {
            "name": bucket["name"],
            "score": 0.0,
            "max_score": 20,
            "state_counts": {state: 0 for state in TERMINAL_STATES},
        }
        for bucket in contract["buckets"]
    }

    for index, (signal, row) in enumerate(zip(signals, rows)):
        path = f"signals[{index}]"
        _require(isinstance(signal, Mapping), f"{path} must be an object")
        _require_exact_keys(
            signal, ("id", "name", "bucket", "state", "points", "evidence"), path
        )
        _require(signal["id"] == row["id"], f"{path}.id moved from contract order")
        _require(signal["name"] == row["name"], f"{path}.name moved")
        _require(signal["bucket"] == row["bucket"], f"{path}.bucket moved")
        state = signal["state"]
        _require(state in TERMINAL_STATES, f"{path}.state is invalid")
        expected_points = contract["points_per_signal"] if state == "present" else 0
        _require(signal["points"] == expected_points, f"{path}.points is inconsistent")
        evidence = signal["evidence"]
        _require(isinstance(evidence, list), f"{path}.evidence must be an array")
        normalized_evidence = [
            _normalize_evidence_receipt(item, f"{path}.evidence[{receipt_index}]")
            for receipt_index, item in enumerate(evidence)
        ]
        _require(evidence == normalized_evidence, f"{path}.evidence is not canonical")

        expected_state_counts[state] += 1
        bucket = expected_bucket_results[row["bucket"]]
        bucket["score"] += float(expected_points)
        bucket["state_counts"][state] += 1

    scoring = result["scoring"]
    _require(isinstance(scoring, Mapping), "scoring must be an object")
    _require_exact_keys(
        scoring,
        (
            "denominator",
            "points_per_signal",
            "share_score",
            "state_counts",
            "per_bucket",
        ),
        "scoring",
    )
    _require(
        scoring["denominator"] == contract["denominator"] == 25,
        "scoring denominator must remain 25",
    )
    _require(
        scoring["points_per_signal"] == contract["points_per_signal"] == 4,
        "points_per_signal must remain four",
    )
    _require(
        scoring["state_counts"] == expected_state_counts,
        "scoring.state_counts does not match signals",
    )
    _require(
        sum(expected_state_counts.values()) == 25,
        "terminal state counts must sum to 25",
    )
    expected_score = float(4 * expected_state_counts["present"])
    _require(scoring["share_score"] == expected_score, "share_score is inconsistent")
    _require(
        scoring["per_bucket"] == expected_bucket_results,
        "scoring.per_bucket does not match signals",
    )

    outcomes = result["reported_unscored"]
    _require(isinstance(outcomes, Mapping), "reported_unscored must be an object")
    _require(
        dict(outcomes) == _normalize_outcomes(outcomes),
        "reported_unscored is not canonical",
    )

    try:
        json.dumps(result, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ScoreResultContractError(
            f"score result is not JSON serializable: {exc}"
        ) from exc
