"""Versioned SHARE 2 concept-equivalence decisions and evidence receipts.

SHARE 1's useful behavior was repository-native mapping: more than one native
field or artifact could prove the same scoring concept.  This module restores
that mechanism without restoring the historical signal-ID drift or truthiness
bugs.  It is deliberately repository-agnostic: adapters submit observed
``RuleMatch`` values, and this module applies the common any-of and terminal
state semantics.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAP_FILENAME = "share2-interpretability-map-1.0.0.json"
MAP_PATH = PROJECT_ROOT / "contracts" / MAP_FILENAME
MAP_NAME = "share2-interpretability-map"
MAP_VERSION = "1.0.0"
MAP_FILE_SHA256 = "0d707e6edcb808a69c0c5a4389cfd5fa4b677042804fdb8235d1651ee4b5a88d"
MAP_SEMANTIC_SHA256 = "e785a36d1bf74da4344850b307b0eb54728636010fe1ae862bab1b8f5109e142"
RUBRIC_FILENAME = "share-rubric-2.0.0-beta.2.json"
RUBRIC_PATH = PROJECT_ROOT / "contracts" / RUBRIC_FILENAME
RUBRIC_VERSION = "2.0.0-beta.2"
RUBRIC_FILE_SHA256 = "761bdfd6971bb1882ddff65ad115440be22aff33eb1b8f4a0d2bc6728458d68a"
RUBRIC_SEMANTIC_SHA256 = "18a7ad85ce8e31cee4d5a9d1b8149bb3a41eea6c82e60eb3cf9cc5a0cd156779"
EVIDENCE_SCHEMA_FILENAME = "share-score-evidence-1.0.0.json"
EVIDENCE_SCHEMA_PATH = PROJECT_ROOT / "contracts" / EVIDENCE_SCHEMA_FILENAME
EVIDENCE_CONTRACT_NAME = "share-score-evidence"
EVIDENCE_CONTRACT_VERSION = "1.0.0"
EVIDENCE_SCHEMA_FILE_SHA256 = "81f2a93d9326e7727f5e287d4097dfb8b6ccda1fc718a7e8bfe88e8b9b99325c"

TERMINAL_STATES = (
    "present",
    "absent",
    "unsupported",
    "not_evaluable",
    "source_missing",
    "failed",
)
OBSERVABILITY_STATES = (
    "complete",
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
    "other",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_PLACEHOLDER_RE = re.compile(
    r"^(?:(?:n/?a|none|unknown|no description)(?:[\s,;|.-]+|$))+$",
    re.I,
)

_PERMISSIVE_LICENSES = {
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-1.0",
    "cc-by-2.0",
    "cc-by-3.0",
    "cc-by-4.0",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
    "cc-zero",
    "cc0-1.0",
    "epl-2.0",
    "gpl-2.0",
    "gpl-3.0",
    "isc",
    "lgpl-3.0",
    "mit",
    "mpl-2.0",
    "odbl-1.0",
    "odc-by-1.0",
    "pddl-1.0",
    "unlicense",
    "us-pd",
    "zlib",
}
_RESTRICTIVE_LICENSES = {
    "all-rights-reserved",
    "cc-by-nc-3.0",
    "cc-by-nc-4.0",
    "cc-by-nc-nd-3.0",
    "cc-by-nc-nd-4.0",
    "cc-by-nc-sa-3.0",
    "cc-by-nc-sa-4.0",
    "cc-by-nd-3.0",
    "cc-by-nd-4.0",
    "copyright",
    "proprietary",
}
_LICENSE_ALIASES = {
    "apache 2.0": "apache-2.0",
    "apache license 2.0": "apache-2.0",
    "bsd 2 clause": "bsd-2-clause",
    "bsd 3 clause": "bsd-3-clause",
    "cc by": "cc-by-4.0",
    "cc by 4.0": "cc-by-4.0",
    "cc by nc": "cc-by-nc-4.0",
    "cc by nc 4.0": "cc-by-nc-4.0",
    "cc by nc nd": "cc-by-nc-nd-4.0",
    "cc by nc sa": "cc-by-nc-sa-4.0",
    "cc by nd": "cc-by-nd-4.0",
    "cc by sa": "cc-by-sa-4.0",
    "cc 0": "cc-zero",
    "cc0": "cc-zero",
    "creative commons zero": "cc-zero",
    "public domain mark": "us-pd",
    "pdm": "us-pd",
    "public domain": "us-pd",
    "mit license": "mit",
    "apache2.0": "apache-2.0",
    "apache 2 0": "apache-2.0",
    "gplv2": "gpl-2.0",
    "gplv3": "gpl-3.0",
    "licence ouverte open licence": "etalab-2.0",
    "open government licence": "ogl-uk-3.0",
    "noconditionsapply": "us-pd",
}
_CREATIVE_COMMONS_URL_RE = re.compile(
    r"creativecommons\.org/(?:publicdomain/zero|licenses/"
    r"(by(?:-nc)?(?:-nd|-sa|-nc-nd|-nc-sa)?))/(\d\.\d)",
    re.I,
)

_LICENSE_NAME_PATTERNS = (
    (re.compile(r"\bcreative commons zero(?: universal)?(?: 1\.0)?\b", re.I), "cc-zero"),
    (re.compile(r"\bcc[- ]?0(?: 1\.0)?(?: universal)?\b", re.I), "cc-zero"),
    (
        re.compile(
            r"\b(?:creative commons )?attribution(?:[- ]sharealike)? 4\.0(?: international)?\b",
            re.I,
        ),
        "cc-by-4.0",
    ),
    (
        re.compile(r"\bcc[- ]by(?: attribution)? 4\.0(?: international)?\b", re.I),
        "cc-by-4.0",
    ),
    (
        re.compile(r"\bcc[- ]by[- ]sa 4\.0(?: international)?\b", re.I),
        "cc-by-sa-4.0",
    ),
    (
        re.compile(r"\bcc[- ]by[- ]nc(?:[- ]sa)? 4\.0(?: international)?\b", re.I),
        "cc-by-nc-4.0",
    ),
    (
        re.compile(r"\bcc[- ]by[- ](?:nc[- ])?nd 4\.0(?: international)?\b", re.I),
        "cc-by-nd-4.0",
    ),
)

OPEN_DATA_EXTENSIONS = frozenset(
    {
        "arrow", "avro", "bed", "cdf", "cif", "csv", "dat", "db",
        "fasta", "fastq", "feather", "fits", "flac", "gff", "geojson",
        "gpkg", "h5", "hdf5", "jpeg", "jpg", "json", "jsonl", "nc", "ndjson",
        "nii", "npy", "npz", "obj", "parquet", "pdb", "ply", "sdf",
        "png", "shp", "sqlite", "tif", "tiff", "tsv", "txt", "vcf", "wav",
        "xml", "yaml", "yml", "zarr",
    }
)

_FORMAT_ALIASES = {
    "application/geo+json": "geojson",
    "application/json": "json",
    "application/ld+json": "json",
    "application/x-hdf5": "hdf5",
    "application/xml": "xml",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "image/geotiff": "tiff",
    "image/jpeg": "jpeg",
    "image/png": "png",
    "image/tif": "tif",
    "image/tiff": "tiff",
    "text/csv": "csv",
    "text/tab-separated-values": "tsv",
    "text/plain": "txt",
    "text/xml": "xml",
}

_OPEN_MAPPING_REGISTRY_PATH = PROJECT_ROOT / "contracts" / "openaire-open-mapping-registry-1.0.0.json"
_OPEN_MAPPING_REGISTRY_SHA256 = "e3eaae114b03d5235734c2b30facc4ca417949b5f1dce59f8b7d4a36e79da348"

_NON_DATA_ARTIFACT_RE = re.compile(
    r"^(?:read[-_ ]?me|license|licence|citation|changelog|contributing|"
    r"requirements|environment|package(?:-lock)?|manifest|metadata|pyproject|setup|"
    r"codebook|data[-_ ]?dictionary|documentation|user[-_ ]?guide)"
    r"(?:[._ -].*)?$",
    re.I,
)


class InterpretabilityContractError(ValueError):
    """A map, observation, or decision violates the frozen rule contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InterpretabilityContractError(message)


def canonical_json_bytes(value: Any) -> bytes:
    """Return the UTF-8 canonical rendering used for evidence identities."""

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _is_absolute_uri(value: str) -> bool:
    parsed = urlparse(value)
    return bool(parsed.scheme) and (
        parsed.scheme in {"urn", "file"} or bool(parsed.netloc)
    )


def _is_timestamp(value: str) -> bool:
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return parsed.tzinfo is not None


@lru_cache(maxsize=1)
def load_interpretability_map(path: Optional[Path] = None) -> dict[str, Any]:
    """Load and structurally verify the machine-readable map."""

    map_path = Path(path) if path is not None else MAP_PATH
    try:
        payload = map_path.read_bytes()
        document = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InterpretabilityContractError(
            f"cannot load interpretability map at {map_path}: {exc}"
        ) from exc

    if path is None:
        _require(
            hashlib.sha256(payload).hexdigest() == MAP_FILE_SHA256,
            "interpretability map bytes moved",
        )

    root = document.get("map")
    _require(isinstance(root, dict), "interpretability map is missing map object")
    _require(root.get("name") == MAP_NAME, "interpretability map name moved")
    _require(root.get("version") == MAP_VERSION, "interpretability map version moved")
    _require(
        sha256_json(root) == MAP_SEMANTIC_SHA256,
        "interpretability map semantic fingerprint moved",
    )
    _require(
        document.get("fingerprints", {}).get("semantic_map_sha256")
        == MAP_SEMANTIC_SHA256,
        "interpretability map recorded fingerprint moved",
    )
    rules = root.get("rules")
    _require(isinstance(rules, list) and len(rules) == 25, "map must contain 25 rules")

    expected_signals = [f"{bucket}{index}" for bucket in "SHARE" for index in range(1, 6)]
    actual_signals = [rule.get("signal_id") for rule in rules]
    _require(actual_signals == expected_signals, "map signal order moved")
    for rule in rules:
        signal_id = rule["signal_id"]
        _require(rule.get("id") == f"{signal_id}.medium-broad.v1", f"{signal_id} rule id moved")
        _require(rule.get("match") == "anyOf", f"{signal_id} must use anyOf")
        forms = rule.get("forms")
        _require(isinstance(forms, list) and forms, f"{signal_id} has no evidence forms")
        form_ids = [form.get("id") for form in forms]
        _require(
            all(isinstance(item, str) and item for item in form_ids)
            and len(form_ids) == len(set(form_ids)),
            f"{signal_id} evidence form ids are invalid",
        )
        _require(
            all(item.startswith(f"{signal_id}.") for item in form_ids),
            f"{signal_id} evidence form namespace moved",
        )
    return document


@lru_cache(maxsize=1)
def load_beta2_rubric(path: Optional[Path] = None) -> dict[str, Any]:
    """Load the exact beta.2 semantic contract used by policy 2.0.0."""

    rubric_path = Path(path) if path is not None else RUBRIC_PATH
    try:
        payload = rubric_path.read_bytes()
        document = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InterpretabilityContractError(
            f"cannot load beta.2 rubric at {rubric_path}: {exc}"
        ) from exc
    if path is None:
        _require(
            hashlib.sha256(payload).hexdigest() == RUBRIC_FILE_SHA256,
            "beta.2 rubric bytes moved",
        )
    contract = document.get("contract")
    _require(isinstance(contract, dict), "beta.2 rubric is missing contract object")
    _require(contract.get("version") == RUBRIC_VERSION, "beta.2 rubric version moved")
    _require(
        sha256_json(contract) == RUBRIC_SEMANTIC_SHA256,
        "beta.2 rubric semantic fingerprint moved",
    )
    _require(
        document.get("fingerprints", {}).get("semantic_contract_sha256")
        == RUBRIC_SEMANTIC_SHA256,
        "beta.2 rubric recorded semantic fingerprint moved",
    )
    _require(
        contract.get("interpretability", {}).get("version") == MAP_VERSION,
        "beta.2 rubric does not bind interpretability map 1.0.0",
    )
    return document


@lru_cache(maxsize=1)
def load_evidence_schema(path: Optional[Path] = None) -> dict[str, Any]:
    """Load and pin the closed evidence-sidecar JSON Schema."""

    schema_path = Path(path) if path is not None else EVIDENCE_SCHEMA_PATH
    try:
        payload = schema_path.read_bytes()
        document = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InterpretabilityContractError(
            f"cannot load evidence schema at {schema_path}: {exc}"
        ) from exc
    if path is None:
        _require(
            hashlib.sha256(payload).hexdigest() == EVIDENCE_SCHEMA_FILE_SHA256,
            "evidence schema bytes moved",
        )
    _require(
        document.get("x-evidence-contract-version") == EVIDENCE_CONTRACT_VERSION,
        "evidence contract version moved",
    )
    _require(document.get("additionalProperties") is False, "evidence schema must be closed")
    return document


@lru_cache(maxsize=1)
def rule_index() -> dict[str, dict[str, Any]]:
    document = load_interpretability_map()
    return {rule["signal_id"]: rule for rule in document["map"]["rules"]}


@lru_cache(maxsize=25)
def accepted_form_ids(signal_id: str) -> frozenset[str]:
    try:
        rule = rule_index()[signal_id]
    except KeyError as exc:
        raise InterpretabilityContractError(f"unknown signal {signal_id!r}") from exc
    return frozenset(form["id"] for form in rule["forms"])


@dataclass(frozen=True)
class RuleMatch:
    """One observed native evidence form, whether matched or explicitly absent."""

    form_id: str
    source: str
    locator: str
    matched: bool
    kind: str = "source_field"
    observed_at: Optional[str] = None
    sha256: Optional[str] = None
    note: Optional[str] = None

    def validate(self, signal_id: str) -> None:
        _require(self.form_id in accepted_form_ids(signal_id), f"{self.form_id} is not approved for {signal_id}")
        _require(isinstance(self.source, str) and bool(self.source.strip()), "evidence source is required")
        _require(_is_absolute_uri(self.source), "evidence source must be an absolute URI")
        _require(isinstance(self.locator, str) and bool(self.locator.strip()), "evidence locator is required")
        _require(isinstance(self.matched, bool), "matched must be boolean")
        _require(self.kind in EVIDENCE_KINDS, f"unknown evidence kind {self.kind!r}")
        _require(
            self.sha256 is None or _SHA256_RE.fullmatch(self.sha256) is not None,
            "evidence sha256 must be lowercase hexadecimal",
        )
        _require(
            self.note is None or (isinstance(self.note, str) and bool(self.note.strip())),
            "evidence note must be a non-empty string or null",
        )
        if self.matched:
            _require(
                isinstance(self.observed_at, str) and _is_timestamp(self.observed_at),
                "positive evidence observed_at must be an ISO 8601 timestamp with timezone",
            )

    def result_receipt(self) -> dict[str, Optional[str]]:
        """Return the existing share-score-result-1.0.0 receipt shape.

        The closed 1.0.0 result schema has no separate form-id property, so the
        canonical locator begins with the stable form ID.  Evidence sidecars
        retain ``form_id`` as its own field.
        """

        note = f"interpretability-map={MAP_VERSION}"
        if self.note:
            note = f"{note}; {self.note}"
        return {
            "kind": self.kind,
            "source": self.source,
            "locator": f"{self.form_id}#{self.locator}",
            "observed_at": self.observed_at,
            "sha256": self.sha256,
            "note": note,
        }

    def sidecar_receipt(self) -> dict[str, Any]:
        return {
            "form_id": self.form_id,
            "kind": self.kind,
            "source_uri": self.source,
            "locator": self.locator,
            "observed_at": self.observed_at,
            "mapping_version": MAP_VERSION,
            "content_sha256": self.sha256,
            "note": self.note,
        }


@dataclass(frozen=True)
class RuleDecision:
    state: str
    evidence: tuple[RuleMatch, ...] = ()

    def __post_init__(self) -> None:
        _require(self.state in TERMINAL_STATES, f"invalid terminal state {self.state!r}")
        _require(
            self.state == "present" or not self.evidence,
            f"{self.state} decisions cannot carry positive evidence",
        )
        _require(
            self.state != "present" or bool(self.evidence),
            "present decisions require positive evidence",
        )

    def result_decision(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "evidence": [match.result_receipt() for match in self.evidence],
        }

    def sidecar_decision(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "evidence": [match.sidecar_receipt() for match in self.evidence],
        }


def decide(
    signal_id: str,
    observations: Iterable[RuleMatch],
    *,
    observability: str,
) -> RuleDecision:
    """Apply the shared any-of rule and explicit missing-state semantics."""

    _require(observability in OBSERVABILITY_STATES, f"invalid observability {observability!r}")
    matches = tuple(observations)
    for match in matches:
        match.validate(signal_id)

    positive = sorted(
        (match for match in matches if match.matched),
        key=lambda item: (item.form_id, item.source, item.locator),
    )
    if positive:
        _require(
            observability not in {"failed", "unsupported", "not_evaluable"},
            f"{observability} evaluation cannot carry positive evidence",
        )
        return RuleDecision("present", tuple(positive))
    if observability == "complete":
        return RuleDecision("absent")
    return RuleDecision(observability)


def build_evidence_bundle(
    record_id: str,
    decisions: Mapping[str, RuleDecision],
) -> tuple[dict[str, Any], bytes, str]:
    """Build the deterministic per-record evidence sidecar object and digest."""

    load_evidence_schema()
    _require(isinstance(record_id, str) and bool(record_id), "record_id is required")
    signal_payload = {
        signal_id: decision.sidecar_decision()
        for signal_id, decision in decisions.items()
        if decision.evidence
    }
    bundle = {
        "evidence_contract": {
            "name": EVIDENCE_CONTRACT_NAME,
            "version": EVIDENCE_CONTRACT_VERSION,
        },
        "interpretability_map": {"name": MAP_NAME, "version": MAP_VERSION},
        "record_id": record_id,
        "signals": signal_payload,
    }
    payload = canonical_json_bytes(bundle)
    return bundle, payload, hashlib.sha256(payload).hexdigest()


def validate_evidence_bundle(bundle: Mapping[str, Any]) -> None:
    """Validate one decoded sidecar record against the frozen evidence contract."""

    load_evidence_schema()
    _require(isinstance(bundle, Mapping), "evidence bundle must be an object")
    _require(
        set(bundle) == {"evidence_contract", "interpretability_map", "record_id", "signals"},
        "evidence bundle root fields moved",
    )
    _require(
        bundle["evidence_contract"]
        == {"name": EVIDENCE_CONTRACT_NAME, "version": EVIDENCE_CONTRACT_VERSION},
        "evidence contract identity moved",
    )
    _require(
        bundle["interpretability_map"] == {"name": MAP_NAME, "version": MAP_VERSION},
        "evidence interpretability-map identity moved",
    )
    _require(
        isinstance(bundle["record_id"], str) and bool(bundle["record_id"]),
        "evidence record_id is required",
    )
    signals = bundle["signals"]
    _require(isinstance(signals, Mapping) and bool(signals), "evidence signals are required")
    for signal_id, decision in signals.items():
        _require(signal_id in rule_index(), f"evidence contains unknown signal {signal_id!r}")
        _require(
            isinstance(decision, Mapping) and set(decision) == {"state", "evidence"},
            f"{signal_id} evidence decision fields moved",
        )
        _require(decision["state"] == "present", f"{signal_id} sidecar must be present")
        receipts = decision["evidence"]
        _require(isinstance(receipts, list) and bool(receipts), f"{signal_id} has no receipts")
        for receipt in receipts:
            _require(
                isinstance(receipt, Mapping)
                and set(receipt)
                == {
                    "form_id",
                    "kind",
                    "source_uri",
                    "locator",
                    "observed_at",
                    "mapping_version",
                    "content_sha256",
                    "note",
                },
                f"{signal_id} receipt fields moved",
            )
            _require(
                receipt["mapping_version"] == MAP_VERSION,
                f"{signal_id} receipt mapping version moved",
            )
            match = RuleMatch(
                form_id=receipt["form_id"],
                source=receipt["source_uri"],
                locator=receipt["locator"],
                matched=True,
                kind=receipt["kind"],
                observed_at=receipt["observed_at"],
                sha256=receipt["content_sha256"],
                note=receipt["note"],
            )
            match.validate(signal_id)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", str(value))).strip()


def decode_json_value(value: Any) -> Any:
    """Decode JSON-valued DuckDB strings without changing ordinary text."""

    if not isinstance(value, str):
        return value
    candidate = value.strip()
    if not candidate or candidate[0] not in "[{":
        return value
    try:
        decoded = json.loads(candidate)
    except json.JSONDecodeError:
        return value
    return decoded if isinstance(decoded, (list, dict)) else value


def flatten_values(value: Any) -> list[Any]:
    """Flatten JSON arrays/objects into their observable scalar leaves."""

    if value is None:
        return []
    decoded = decode_json_value(value)
    if isinstance(decoded, Mapping):
        rows: list[Any] = []
        for item in decoded.values():
            rows.extend(flatten_values(item))
        return rows
    if isinstance(decoded, Sequence) and not isinstance(decoded, (str, bytes, bytearray)):
        rows = []
        for item in decoded:
            rows.extend(flatten_values(item))
        return rows
    return [decoded]


def description_is_substantive(value: Any, *, minimum_characters: int = 100) -> bool:
    normalized = normalize_text(value)
    return len(normalized) >= minimum_characters and _PLACEHOLDER_RE.fullmatch(normalized) is None


def resolve_license(value: Any) -> Optional[tuple[str, str]]:
    """Return ``(canonical_id, permissive|restrictive)`` for recognized licenses."""

    if value is None:
        return None
    normalized = _WS_RE.sub(" ", str(value).strip().casefold()).rstrip("/")
    if not normalized or normalized in {"none", "null", "notspecified", "unspecified"}:
        return None
    exact_mapping = _open_mapping_license_aliases().get(normalized)
    if exact_mapping is not None:
        return exact_mapping
    match = _CREATIVE_COMMONS_URL_RE.search(normalized)
    if match:
        family, version = match.groups()
        license_id = "cc-zero" if family is None else f"cc-{family}-{version}"
    else:
        named = next(
            (license_id for pattern, license_id in _LICENSE_NAME_PATTERNS if pattern.search(normalized)),
            None,
        )
        if named is not None:
            license_id = named
        else:
            key = normalized.replace("_", " ").replace("-", " ")
            key = _WS_RE.sub(" ", key)
            license_id = _LICENSE_ALIASES.get(key, key.replace(" ", "-"))
            compact = re.sub(r"-+", "-", normalized.replace("_", "-").replace(" ", "-"))
            if compact.startswith("cc-by"):
                if any(part in {"nc", "nd"} for part in compact.split("-")):
                    return compact, "restrictive"
                return compact, "permissive"
            if compact.startswith("cc0") or compact.startswith("cc-zero"):
                return "cc-zero", "permissive"
            gpl = re.fullmatch(r"gpl-([23])\.0(?:-or-later|-only)?", compact)
            if gpl:
                return f"gpl-{gpl.group(1)}.0", "permissive"
            if compact == "mit-license":
                license_id = "mit"
            elif compact in {"apache2.0", "apache-2.0-license"}:
                license_id = "apache-2.0"
    if license_id in _PERMISSIVE_LICENSES:
        return license_id, "permissive"
    if license_id in _RESTRICTIVE_LICENSES:
        return license_id, "restrictive"
    return None


def license_is_clear(value: Any) -> bool:
    return resolve_license(value) is not None


def license_is_permissive(value: Any) -> bool:
    resolution = resolve_license(value)
    if resolution is not None:
        return resolution[1] == "permissive"
    normalized = normalize_text(value).casefold().replace("_", "-").replace(" ", "-")
    return normalized in {"other-open", "open-license", "open-data-license"}


@lru_cache(maxsize=1)
def _open_mapping_license_aliases() -> dict[str, tuple[str, str]]:
    try:
        payload = _OPEN_MAPPING_REGISTRY_PATH.read_bytes()
        if hashlib.sha256(payload).hexdigest() != _OPEN_MAPPING_REGISTRY_SHA256:
            return {}
        registry = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return {
        normalize_text(item["source"]).casefold(): (
            item["canonical_id"],
            item["classification"],
        )
        for item in registry.get("license_aliases", ())
    }


def _file_extension(value: Any) -> str:
    name = str(value or "").split("?", 1)[0].split("#", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
    parts = name.casefold().split(".")
    compressors = {"br", "bz2", "gz", "lz4", "xz", "z", "zst"}
    while len(parts) > 1 and parts[-1] in compressors:
        parts.pop()
    return parts[-1] if len(parts) > 1 else ""


def has_open_data_format(values: Any, *, document_data: bool = False) -> bool:
    candidates = flatten_values(values)
    for value in candidates:
        normalized = normalize_text(value).casefold().lstrip(".")
        basename = str(value or "").split("?", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
        extension = _file_extension(value)
        if _NON_DATA_ARTIFACT_RE.fullmatch(basename):
            continue
        declared = _FORMAT_ALIASES.get(normalized.split(";", 1)[0])
        uri_token = basename.casefold().lstrip(".")
        if "+xml" in normalized:
            declared = "xml"
        if (
            extension in OPEN_DATA_EXTENSIONS
            or normalized in OPEN_DATA_EXTENSIONS
            or declared in OPEN_DATA_EXTENSIONS
            or uri_token in OPEN_DATA_EXTENSIONS
        ):
            return True
        if document_data and (extension == "pdf" or normalized == "pdf"):
            return True
    return False


def embargo_is_inactive(
    *,
    access_status: Any,
    embargo_date: Any,
    observed_at: str,
) -> Optional[bool]:
    """Classify no-embargo as of the snapshot observation date.

    ``None`` means the supplied evidence cannot establish the answer.
    """

    access = normalize_text(access_status).casefold().replace("_", " ")
    if access in {"closed", "controlled", "restricted"}:
        return False
    if access in {"open", "open access", "public", "public access", "available now"}:
        if embargo_date is None or not normalize_text(embargo_date):
            return True
    if access == "embargoed" or normalize_text(embargo_date):
        try:
            cutoff = date.fromisoformat(str(observed_at)[:10])
            embargo = date.fromisoformat(str(embargo_date)[:10])
        except ValueError:
            return None
        return embargo <= cutoff
    return None


def utc_observed_at() -> str:
    """Return a canonical UTC timestamp for newly harvested evidence only."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
