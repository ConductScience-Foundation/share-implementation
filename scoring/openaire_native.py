"""Deterministic OpenAIRE Graph native-evidence adapter.

This adapter is deliberately separate from ``normalized_production_snapshot``.
It accepts only rows emitted by the exact frozen-ID join query and never treats
the all-current OpenAIRE table as the ShareScore eligibility population.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

from .normalized_production_snapshot import (
    OPEN_MAPPING_REGISTRY_SHA256,
    _DESCRIPTION_PLACEHOLDER,
    _LICENSE_ALIASES,
    _PERMISSIVE_LICENSES,
    _RESTRICTIVE_LICENSES,
    _normalize_exact_mapping_source,
    _normalize_text,
    _resolve_license,
    load_open_mapping_registry,
)
from .share2_candidate import EXPECTED_RUBRIC_VERSION, score_candidate_signals


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NATIVE_CONTRACT_FILENAME = "openaire-native-evidence-1.0.0.json"
NATIVE_CONTRACT_PATH = PROJECT_ROOT / "contracts" / NATIVE_CONTRACT_FILENAME
NATIVE_CONTRACT_NAME = "sharescore-openaire-native-evidence"
NATIVE_CONTRACT_VERSION = "1.0.0"
NATIVE_CONTRACT_SHA256 = (
    "877787010ea9e78fbc96e5bb84b9cff6215ca67653e8c4fe1084390dd673dbcd"
)
NATIVE_ADAPTER_NAME = "openaire-graph-native"
NATIVE_ADAPTER_VERSION = "1.0.0"
SOURCE_TABLE = "openaire-graph.oag_v10_6_0.datasets"
SOURCE_LOCATION = "EU"
REPOSITORY_ID = "openaire"
EXPECTED_FROZEN_IDS = 73_442_068

_ALLOWED_FIELDS = {
    "frozen_source_id",
    "native_id",
    "bestAccessRight",
    "embargoEndDate",
    "descriptions",
    "instances",
    "subjects",
    "authors",
}
_SUPPORTED_SIGNALS = {"S4", "H2", "H5", "A1", "A2", "A3", "A4"}
_UNSUPPORTED_SIGNALS = (
    "S1",
    "S2",
    "S3",
    "S5",
    "H1",
    "H3",
    "H4",
    "A5",
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "E1",
    "E2",
    "E3",
    "E4",
    "E5",
)
_COAR_ACCESS_SCHEME = (
    "http://vocabularies.coar-repositories.org/documentation/access_rights/"
)
_ACCESS_BY_CODE = {
    "c_abf2": ("OPEN", "open"),
    "c_f1cf": ("EMBARGO", "embargoed"),
    "c_16ec": ("RESTRICTED", "restricted"),
    "c_14cb": ("CLOSED", "closed"),
}
_ACCESS_RANK = {"open": 0, "embargoed": 1, "restricted": 2, "closed": 3}
_CONTROLLED_SUBJECT_SCHEMES = {"FOS", "SDG"}
_FREE_TEXT_SUBJECT_SCHEMES = {"keyword"}
_PERSON_PID_SCHEMES = {"orcid"}
_ORCID = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
_WS = re.compile(r"\s+")


class OpenAIRENativeContractError(ValueError):
    """Pinned native contract bytes or semantics have moved."""


class OpenAIRENativeRecordError(ValueError):
    """A row violates the exact frozen/native join boundary."""


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OpenAIRENativeRecordError(
            f"native value is not canonical JSON: {exc}"
        ) from exc


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


@lru_cache(maxsize=1)
def load_native_contract() -> dict[str, Any]:
    try:
        payload = NATIVE_CONTRACT_PATH.read_bytes()
    except OSError as exc:
        raise OpenAIRENativeContractError(
            f"cannot load native contract at {NATIVE_CONTRACT_PATH}: {exc}"
        ) from exc
    digest = hashlib.sha256(payload).hexdigest()
    if digest != NATIVE_CONTRACT_SHA256:
        raise OpenAIRENativeContractError(
            "native contract bytes moved; expected "
            f"{NATIVE_CONTRACT_SHA256}, got {digest}"
        )
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OpenAIRENativeContractError(
            f"native contract is not UTF-8 JSON: {exc}"
        ) from exc
    contract = document.get("contract")
    expected_identity = {
        "name": NATIVE_CONTRACT_NAME,
        "version": NATIVE_CONTRACT_VERSION,
        "repository_id": REPOSITORY_ID,
        "adapter_name": NATIVE_ADAPTER_NAME,
        "adapter_version": NATIVE_ADAPTER_VERSION,
        "source_project": "openaire-graph",
        "source_dataset": "oag_v10_6_0",
        "source_table": "datasets",
        "source_location": SOURCE_LOCATION,
        "source_model_version": "10.6.0",
        "source_documentation": (
            "https://graph.openaire.eu/docs/10.6.0/data-model/entities/"
            "research-product/"
        ),
        "cloud_documentation": "https://graph.openaire.eu/docs/cloud-access/",
    }
    if contract != expected_identity:
        raise OpenAIRENativeContractError("native contract identity moved")
    frozen = document.get("frozen_eligibility", {})
    if frozen.get("expected_unique_ids") != EXPECTED_FROZEN_IDS:
        raise OpenAIRENativeContractError("frozen eligibility count moved")
    if document.get("unsupported_signals") != list(_UNSUPPORTED_SIGNALS):
        raise OpenAIRENativeContractError("unsupported signal boundary moved")
    if set(document.get("signals", {})) != _SUPPORTED_SIGNALS:
        raise OpenAIRENativeContractError("supported signal boundary moved")
    if document.get("license_vocabulary", {}).get(
        "registry_sha256"
    ) != OPEN_MAPPING_REGISTRY_SHA256:
        raise OpenAIRENativeContractError("license registry receipt moved")
    return document


NATIVE_ADAPTER_SHA256 = hashlib.sha256(
    _canonical_bytes(
        {
            "adapter": NATIVE_ADAPTER_NAME,
            "version": NATIVE_ADAPTER_VERSION,
            "contract_sha256": NATIVE_CONTRACT_SHA256,
            "license_registry_sha256": OPEN_MAPPING_REGISTRY_SHA256,
            "rubric_version": EXPECTED_RUBRIC_VERSION,
        }
    )
).hexdigest()


def _parse_evaluation_time(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise OpenAIRENativeRecordError("evaluation_time must be a non-empty string")
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise OpenAIRENativeRecordError(
            "evaluation_time must be an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise OpenAIRENativeRecordError("evaluation_time must include a timezone")
    return parsed.astimezone(timezone.utc)


def _format_time(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_evaluation_time(value: str) -> str:
    """Validate and return a canonical UTC evaluation timestamp."""

    return _format_time(_parse_evaluation_time(value))


def _coerce_json(value: Any, field: str) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped == "null":
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise OpenAIRENativeRecordError(
            f"{field} contains malformed serialized JSON: {exc}"
        ) from exc


def _normalize_row(record: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise OpenAIRENativeRecordError("native record must be an object")
    unknown = sorted(set(record) - _ALLOWED_FIELDS)
    if unknown:
        raise OpenAIRENativeRecordError(
            "native record contains unknown field(s): " + ", ".join(unknown)
        )
    for required in ("frozen_source_id", "native_id"):
        value = record.get(required)
        if not isinstance(value, str) or not value:
            raise OpenAIRENativeRecordError(f"{required} must be a non-empty string")
        if not value.isascii():
            raise OpenAIRENativeRecordError(f"{required} must be ASCII")
    if record["frozen_source_id"] != record["native_id"]:
        raise OpenAIRENativeRecordError(
            "frozen_source_id and native_id must match by exact string equality"
        )
    normalized = dict(record)
    for field in (
        "bestAccessRight",
        "descriptions",
        "instances",
        "subjects",
        "authors",
    ):
        normalized[field] = _coerce_json(record.get(field), field)
    embargo = record.get("embargoEndDate")
    if embargo is not None and not isinstance(embargo, str):
        raise OpenAIRENativeRecordError("embargoEndDate must be a string or null")
    return normalized


def _receipt(
    *,
    locator: Optional[str],
    observed_at: str,
    note: str,
    evidence_value: Any,
    kind: str = "source_field",
) -> dict[str, Any]:
    return {
        "kind": kind,
        "source": SOURCE_TABLE,
        "locator": locator,
        "observed_at": observed_at,
        "sha256": _sha256(evidence_value),
        "note": note,
    }


def _decision(
    state: str,
    *,
    locator: Optional[str],
    observed_at: str,
    note: str,
    evidence_value: Any,
    kind: str = "source_field",
) -> dict[str, Any]:
    return {
        "state": state,
        "evidence": [
            _receipt(
                locator=locator,
                observed_at=observed_at,
                note=note,
                evidence_value=evidence_value,
                kind=kind,
            )
        ],
    }


def _field_failure(field: str, observed_at: str, value: Any, message: str) -> dict[str, Any]:
    return _decision(
        "failed",
        locator=field,
        observed_at=observed_at,
        note=message,
        evidence_value=value,
        kind="error",
    )


def _as_array(record: Mapping[str, Any], field: str) -> tuple[Optional[list[Any]], Optional[str]]:
    value = record.get(field)
    if value is None:
        return None, None
    if not isinstance(value, list):
        return None, f"{field} must be an array or null"
    return value, None


def _provenance_note(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "provenance=none"
    provenance = value.get("provenance")
    trust = value.get("trust")
    parts = []
    if isinstance(provenance, str) and provenance.strip():
        parts.append("provenance=" + _WS.sub(" ", provenance.strip()))
    if isinstance(trust, (str, int, float)) and not isinstance(trust, bool):
        parts.append(f"trust={trust}")
    return "; ".join(parts) if parts else "provenance=none"


def _subject_decision(record: Mapping[str, Any], observed_at: str) -> dict[str, Any]:
    subjects, error = _as_array(record, "subjects")
    if error:
        return _field_failure("subjects", observed_at, record.get("subjects"), error)
    if not subjects:
        return _decision(
            "source_missing",
            locator="subjects",
            observed_at=observed_at,
            note="openaire.native.subject-controlled.v1: subjects are missing",
            evidence_value=None,
        )
    unknown_scheme = False
    malformed = False
    for index, item in enumerate(subjects):
        if not isinstance(item, Mapping) or not isinstance(item.get("subject"), Mapping):
            malformed = True
            continue
        subject = item["subject"]
        scheme = subject.get("scheme")
        value = subject.get("value")
        if not isinstance(scheme, str) or not isinstance(value, str) or not value.strip():
            malformed = True
            continue
        if scheme in _CONTROLLED_SUBJECT_SCHEMES:
            evidence = {
                "scheme": scheme,
                "value": value,
                "provenance": item.get("provenance"),
            }
            return _decision(
                "present",
                locator=f"subjects[{index}].subject",
                observed_at=observed_at,
                note=(
                    "openaire.native.subject-controlled.v1: explicitly "
                    f"scheme-qualified {scheme} subject; "
                    + _provenance_note(item.get("provenance"))
                ),
                evidence_value=evidence,
                kind="detector",
            )
        if scheme not in _FREE_TEXT_SUBJECT_SCHEMES:
            unknown_scheme = True
    if malformed:
        return _field_failure(
            "subjects",
            observed_at,
            subjects,
            "openaire.native.subject-controlled.v1: malformed subject entry",
        )
    return _decision(
        "not_evaluable" if unknown_scheme else "absent",
        locator="subjects",
        observed_at=observed_at,
        note=(
            "openaire.native.subject-controlled.v1: no approved controlled "
            + ("subject scheme; unknown scheme present" if unknown_scheme else "subject scheme")
        ),
        evidence_value=subjects,
        kind="detector",
    )


def _valid_orcid(value: str) -> bool:
    compact = value.replace("-", "")
    if not _ORCID.fullmatch(value) or len(compact) != 16:
        return False
    total = 0
    for character in compact[:15]:
        total = (total + int(character)) * 2
    remainder = total % 11
    result = (12 - remainder) % 11
    check = "X" if result == 10 else str(result)
    return compact[-1] == check


def _contributor_pid_decision(
    record: Mapping[str, Any], observed_at: str
) -> dict[str, Any]:
    authors, error = _as_array(record, "authors")
    if error:
        return _field_failure("authors", observed_at, record.get("authors"), error)
    if not authors:
        return _decision(
            "source_missing",
            locator="authors",
            observed_at=observed_at,
            note="openaire.native.contributor-pid.v1: authors are missing",
            evidence_value=None,
        )
    unknown_scheme = False
    invalid_approved_pid = False
    malformed = False
    saw_pid = False
    for index, author in enumerate(authors):
        if not isinstance(author, Mapping):
            malformed = True
            continue
        pid = author.get("pid")
        if pid is None:
            continue
        saw_pid = True
        if not isinstance(pid, Mapping) or not isinstance(pid.get("id"), Mapping):
            malformed = True
            continue
        identifier = pid["id"]
        scheme = identifier.get("scheme")
        value = identifier.get("value")
        if not isinstance(scheme, str) or not isinstance(value, str) or not value.strip():
            malformed = True
            continue
        normalized_scheme = scheme.casefold()
        if normalized_scheme not in _PERSON_PID_SCHEMES:
            unknown_scheme = True
            continue
        if not _valid_orcid(value.strip().upper()):
            invalid_approved_pid = True
            continue
        evidence = {
            "scheme": normalized_scheme,
            "value": value.strip().upper(),
            "provenance": pid.get("provenance"),
        }
        return _decision(
            "present",
            locator=f"authors[{index}].pid.id",
            observed_at=observed_at,
            note=(
                "openaire.native.contributor-pid.v1: valid explicitly "
                "scheme-qualified ORCID; "
                + _provenance_note(pid.get("provenance"))
            ),
            evidence_value=evidence,
            kind="detector",
        )
    if malformed:
        return _field_failure(
            "authors",
            observed_at,
            authors,
            "openaire.native.contributor-pid.v1: malformed author PID entry",
        )
    if invalid_approved_pid or unknown_scheme:
        return _decision(
            "not_evaluable",
            locator="authors[*].pid.id",
            observed_at=observed_at,
            note=(
                "openaire.native.contributor-pid.v1: PID evidence uses an "
                "unapproved scheme or fails approved-scheme validation"
            ),
            evidence_value=authors,
            kind="detector",
        )
    return _decision(
        "absent",
        locator="authors[*].pid.id",
        observed_at=observed_at,
        note=(
            "openaire.native.contributor-pid.v1: no contributor PID is declared"
            if not saw_pid
            else "openaire.native.contributor-pid.v1: no approved contributor PID"
        ),
        evidence_value=authors,
        kind="detector",
    )


def _description_decision(record: Mapping[str, Any], observed_at: str) -> dict[str, Any]:
    descriptions, error = _as_array(record, "descriptions")
    if error:
        return _field_failure(
            "descriptions", observed_at, record.get("descriptions"), error
        )
    if not descriptions:
        return _decision(
            "source_missing",
            locator="descriptions",
            observed_at=observed_at,
            note="openaire.native.description-substantive.v1: descriptions are missing",
            evidence_value=None,
        )
    if any(not isinstance(value, str) for value in descriptions):
        return _field_failure(
            "descriptions",
            observed_at,
            descriptions,
            "openaire.native.description-substantive.v1: non-string description entry",
        )
    best_index = 0
    best_normalized = ""
    for index, value in enumerate(descriptions):
        normalized = _normalize_text(value)
        if len(normalized) > len(best_normalized):
            best_index = index
            best_normalized = normalized
        placeholder = _DESCRIPTION_PLACEHOLDER.fullmatch(normalized) is not None
        if len(normalized) >= 100 and not placeholder:
            return _decision(
                "present",
                locator=f"descriptions[{index}]",
                observed_at=observed_at,
                note=(
                    "openaire.native.description-substantive.v1: HTML-stripped "
                    f"normalized length is {len(normalized)}; threshold is 100; "
                    "placeholder=false"
                ),
                evidence_value=value,
                kind="detector",
            )
    placeholder = _DESCRIPTION_PLACEHOLDER.fullmatch(best_normalized) is not None
    return _decision(
        "absent",
        locator=f"descriptions[{best_index}]",
        observed_at=observed_at,
        note=(
            "openaire.native.description-substantive.v1: longest HTML-stripped "
            f"normalized length is {len(best_normalized)}; threshold is 100; "
            f"placeholder={str(placeholder).lower()}"
        ),
        evidence_value=descriptions[best_index],
        kind="detector",
    )


def _access_candidates(
    record: Mapping[str, Any]
) -> tuple[list[tuple[str, str, Mapping[str, Any]]], bool, bool]:
    candidates: list[tuple[str, str, Mapping[str, Any]]] = []
    saw_explicit = False
    malformed = False

    raw_candidates: list[tuple[str, Any]] = [("bestAccessRight", record.get("bestAccessRight"))]
    instances, instance_error = _as_array(record, "instances")
    if instance_error:
        malformed = True
    elif instances:
        for index, instance in enumerate(instances):
            if not isinstance(instance, Mapping):
                malformed = True
                continue
            raw_candidates.append(
                (f"instances[{index}].accessRight", instance.get("accessRight"))
            )

    for locator, access in raw_candidates:
        if access is None:
            continue
        saw_explicit = True
        if not isinstance(access, Mapping):
            malformed = True
            continue
        scheme = access.get("scheme")
        code = access.get("code")
        label = access.get("label")
        if not isinstance(scheme, str) or not isinstance(code, str):
            malformed = True
            continue
        expected = _ACCESS_BY_CODE.get(code)
        if scheme != _COAR_ACCESS_SCHEME or expected is None:
            continue
        expected_label, canonical = expected
        if label is not None and (
            not isinstance(label, str) or label.strip().casefold() != expected_label.casefold()
        ):
            malformed = True
            continue
        candidates.append((locator, canonical, access))
    return candidates, saw_explicit, malformed


def _selected_access(
    record: Mapping[str, Any]
) -> tuple[Optional[tuple[str, str, Mapping[str, Any]]], bool, bool]:
    candidates, saw_explicit, malformed = _access_candidates(record)
    if not candidates:
        return None, saw_explicit, malformed
    best = next((item for item in candidates if item[0] == "bestAccessRight"), None)
    if best is not None:
        return best, saw_explicit, malformed
    return min(candidates, key=lambda item: (_ACCESS_RANK[item[1]], item[0])), saw_explicit, malformed


def _access_decision(record: Mapping[str, Any], observed_at: str) -> dict[str, Any]:
    selected, saw_explicit, malformed = _selected_access(record)
    if selected is not None:
        locator, canonical, evidence = selected
        return _decision(
            "present",
            locator=locator,
            observed_at=observed_at,
            note=(
                "openaire.native.access-declared.v1: exact COAR access state is "
                f"{canonical}"
            ),
            evidence_value=evidence,
        )
    if malformed:
        return _field_failure(
            "bestAccessRight,instances[*].accessRight",
            observed_at,
            {
                "bestAccessRight": record.get("bestAccessRight"),
                "instances": record.get("instances"),
            },
            "openaire.native.access-declared.v1: malformed access evidence",
        )
    return _decision(
        "not_evaluable" if saw_explicit else "source_missing",
        locator="bestAccessRight,instances[*].accessRight",
        observed_at=observed_at,
        note=(
            "openaire.native.access-declared.v1: explicit access is outside the "
            "pinned COAR vocabulary"
            if saw_explicit
            else "openaire.native.access-declared.v1: access evidence is missing"
        ),
        evidence_value=None if not saw_explicit else {
            "bestAccessRight": record.get("bestAccessRight"),
            "instances": record.get("instances"),
        },
    )


def _license_values(
    record: Mapping[str, Any]
) -> tuple[Optional[list[tuple[str, str]]], Optional[str]]:
    instances, error = _as_array(record, "instances")
    if error:
        return None, error
    if not instances:
        return [], None
    licenses: list[tuple[str, str]] = []
    for index, instance in enumerate(instances):
        if not isinstance(instance, Mapping):
            return None, f"instances[{index}] must be an object"
        value = instance.get("license")
        if value is None:
            continue
        if not isinstance(value, str):
            return None, f"instances[{index}].license must be a string or null"
        if value.strip():
            licenses.append((f"instances[{index}].license", value))
    return licenses, None


def _license_decisions(
    record: Mapping[str, Any], observed_at: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    licenses, error = _license_values(record)
    if error:
        failed = _field_failure("instances", observed_at, record.get("instances"), error)
        return failed, failed
    if not licenses:
        missing = _decision(
            "source_missing",
            locator="instances[*].license",
            observed_at=observed_at,
            note="openaire.native.license-recognized.v1: license evidence is missing",
            evidence_value=None,
        )
        return missing, _decision(
            "source_missing",
            locator="instances[*].license",
            observed_at=observed_at,
            note="openaire.native.license-open-data.v1: license evidence is missing",
            evidence_value=None,
        )

    resolved: list[tuple[str, str, str, str]] = []
    unknown: list[tuple[str, str]] = []
    for locator, value in licenses:
        resolution = _resolve_license(value, REPOSITORY_ID)
        if resolution is None:
            unknown.append((locator, value))
        else:
            license_id, classification = resolution
            resolved.append((locator, value, license_id, classification))

    if resolved:
        first = resolved[0]
        a2 = _decision(
            "present",
            locator=first[0],
            observed_at=observed_at,
            note=(
                "openaire.native.license-recognized.v1: exact recognized license "
                f"is {first[2]}"
            ),
            evidence_value=first[1],
        )
    else:
        a2 = _decision(
            "not_evaluable",
            locator="instances[*].license",
            observed_at=observed_at,
            note=(
                "openaire.native.license-recognized.v1: explicit licenses are "
                "outside the pinned vocabulary"
            ),
            evidence_value=[value for _, value in unknown],
        )

    classifications = {item[3] for item in resolved}
    if unknown or not resolved or len(classifications) != 1:
        a3 = _decision(
            "not_evaluable",
            locator="instances[*].license",
            observed_at=observed_at,
            note=(
                "openaire.native.license-open-data.v1: license set is unknown or "
                "has conflicting permissiveness classifications"
            ),
            evidence_value=[value for _, value in licenses],
            kind="detector",
        )
    else:
        classification = next(iter(classifications))
        a3 = _decision(
            "present" if classification == "permissive" else "absent",
            locator="instances[*].license",
            observed_at=observed_at,
            note=(
                "openaire.native.license-open-data.v1: all explicit licenses "
                f"resolve consistently as {classification}"
            ),
            evidence_value=[
                {"license": item[1], "canonical": item[2]} for item in resolved
            ],
            kind="detector",
        )
    return a2, a3


def _parse_embargo_date(value: str) -> Optional[date]:
    normalized = value.strip()
    if not normalized:
        return None
    try:
        return date.fromisoformat(normalized)
    except ValueError:
        pass
    candidate = normalized[:-1] + "+00:00" if normalized.endswith("Z") else normalized
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise OpenAIRENativeRecordError(
            "embargoEndDate must be an ISO-8601 date or timestamp"
        ) from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.date()


def _embargo_decision(
    record: Mapping[str, Any], observed_at: str, evaluation_time: datetime
) -> dict[str, Any]:
    selected, saw_explicit, malformed = _selected_access(record)
    if selected is None:
        if malformed:
            return _field_failure(
                "bestAccessRight,instances[*].accessRight",
                observed_at,
                {
                    "bestAccessRight": record.get("bestAccessRight"),
                    "instances": record.get("instances"),
                },
                "openaire.native.embargo-inactive.v1: malformed access evidence",
            )
        return _decision(
            "not_evaluable" if saw_explicit else "source_missing",
            locator="bestAccessRight,instances[*].accessRight,embargoEndDate",
            observed_at=observed_at,
            note=(
                "openaire.native.embargo-inactive.v1: access state is outside "
                "the pinned COAR vocabulary"
                if saw_explicit
                else "openaire.native.embargo-inactive.v1: access evidence is missing"
            ),
            evidence_value=None,
            kind="detector",
        )
    locator, access, access_evidence = selected
    embargo_raw = record.get("embargoEndDate")
    try:
        embargo_end = _parse_embargo_date(embargo_raw) if embargo_raw else None
    except OpenAIRENativeRecordError:
        return _decision(
            "not_evaluable",
            locator=f"{locator},embargoEndDate",
            observed_at=observed_at,
            note="openaire.native.embargo-inactive.v1: malformed embargo end date",
            evidence_value={"access": access_evidence, "embargoEndDate": embargo_raw},
            kind="detector",
        )
    evaluation_date = evaluation_time.date()
    if access in {"restricted", "closed"}:
        state = "absent"
        reason = f"COAR access state is {access}"
    elif access == "embargoed":
        state = "present" if embargo_end is not None and embargo_end <= evaluation_date else "absent"
        reason = (
            f"embargo ended on {embargo_end.isoformat()}"
            if state == "present"
            else "embargo is active or has no classifiable end date"
        )
    elif embargo_end is not None and embargo_end > evaluation_date:
        state = "not_evaluable"
        reason = "open COAR state conflicts with a future embargo end date"
    else:
        state = "present"
        reason = "open COAR state has no active embargo"
    return _decision(
        state,
        locator=f"{locator},embargoEndDate",
        observed_at=observed_at,
        note=(
            "openaire.native.embargo-inactive.v1: "
            f"{reason} at evaluation date {evaluation_date.isoformat()}"
        ),
        evidence_value={"access": access_evidence, "embargoEndDate": embargo_raw},
        kind="detector",
    )


def recognized_license_query_values() -> list[str]:
    """Return enumerable exact values for the aggregate coverage query.

    The Python adapter remains authoritative because its Creative Commons URL
    matcher is intentionally not fully enumerable. The SQL result is therefore
    named a candidate count rather than an exact scoring outcome.
    """

    registry = load_open_mapping_registry()
    values = {
        _normalize_exact_mapping_source(item["source"])
        for item in registry["license_aliases"]
    }
    values.update(_LICENSE_ALIASES)
    values.update(_PERMISSIVE_LICENSES)
    values.update(_RESTRICTIVE_LICENSES)
    return sorted(values)


def native_query_parameters() -> dict[str, Any]:
    contract = load_native_contract()
    return {
        "coar_access_scheme": _COAR_ACCESS_SCHEME,
        "coar_access_codes": sorted(_ACCESS_BY_CODE),
        "recognized_license_values": recognized_license_query_values(),
        "controlled_subject_schemes": contract["controlled_subject_schemes"],
        "person_pid_schemes": contract["person_pid_schemes"],
    }


def adapt_openaire_native_record(
    record: Mapping[str, Any], *, evaluation_time: str
) -> dict[str, Any]:
    """Build a canonical, provenance-preserving result for one frozen row."""

    contract = load_native_contract()
    normalized = _normalize_row(record)
    evaluated_at = _parse_evaluation_time(evaluation_time)
    observed_at = _format_time(evaluated_at)

    a2, a3 = _license_decisions(normalized, observed_at)
    decisions: dict[str, Any] = {
        "S4": _subject_decision(normalized, observed_at),
        "H2": _contributor_pid_decision(normalized, observed_at),
        "H5": _description_decision(normalized, observed_at),
        "A1": _access_decision(normalized, observed_at),
        "A2": a2,
        "A3": a3,
        "A4": _embargo_decision(normalized, observed_at, evaluated_at),
    }
    for signal_id in _UNSUPPORTED_SIGNALS:
        decisions[signal_id] = _decision(
            "unsupported",
            locator=None,
            observed_at=observed_at,
            note=(
                "openaire.native.unsupported.v1: signal is outside the core-table "
                "pilot boundary"
            ),
            evidence_value={
                "contract_sha256": NATIVE_CONTRACT_SHA256,
                "signal_id": signal_id,
            },
            kind="policy",
        )

    result = score_candidate_signals(
        decisions,
        record_id=normalized["frozen_source_id"],
        repository_id=REPOSITORY_ID,
    )
    source_projection = {
        field: normalized.get(field)
        for field in (
            "native_id",
            "bestAccessRight",
            "embargoEndDate",
            "descriptions",
            "instances",
            "subjects",
            "authors",
        )
    }
    return {
        "native_evidence_contract": {
            "name": NATIVE_CONTRACT_NAME,
            "version": NATIVE_CONTRACT_VERSION,
            "sha256": NATIVE_CONTRACT_SHA256,
        },
        "source": {
            "table": SOURCE_TABLE,
            "location": SOURCE_LOCATION,
            "model_version": contract["contract"]["source_model_version"],
            "frozen_score_release_version": contract["frozen_eligibility"][
                "score_release_version"
            ],
            "frozen_source_id": normalized["frozen_source_id"],
            "native_id": normalized["native_id"],
            "source_row_sha256": _sha256(source_projection),
        },
        "adapter": {
            "name": NATIVE_ADAPTER_NAME,
            "version": NATIVE_ADAPTER_VERSION,
            "sha256": NATIVE_ADAPTER_SHA256,
        },
        "evaluation_time": observed_at,
        "result": result,
    }
