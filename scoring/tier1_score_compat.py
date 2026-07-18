"""SHARE 2.0-beta.2 medium-broad rich-record adapters.

The published 0.3.0 builders in :mod:`scoring.tier1_score` remain available for
historical reproduction.  This module owns the separately versioned 0.4.0
compatibility baseline: repository fields are translated to approved evidence
forms, then the shared interpretability engine applies any-of and terminal-state
semantics.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .interpretability import (
    RuleDecision,
    RuleMatch,
    InterpretabilityContractError,
    accepted_form_ids,
    decide,
    decode_json_value,
    description_is_substantive,
    embargo_is_inactive,
    flatten_values,
    has_open_data_format,
    license_is_clear,
    license_is_permissive,
    load_beta2_rubric,
    normalize_text,
    resolve_license,
)
from .tier1_score import RepoScorer


RUBRIC_VERSION = "2.0.0-beta.2"
POLICY_VERSION = "2.0.0"
SIGNAL_IDS = tuple(
    signal["id"]
    for bucket in load_beta2_rubric()["contract"]["buckets"]
    for signal in bucket["signals"]
)
R_SIGNALS = frozenset({"R1", "R2", "R3", "R4", "R5"})
PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "contracts" / "rich-reharvest-policies-2.0.0.json"
POLICY_FILE_SHA256 = "fe5ee8fb02e06ed93ce8825e65f6ef7c60a51d93e968c644edb54e5949bdffe6"
POLICY_SEMANTIC_SHA256 = "b651ac7542a0e6832f25f92ee3352f2da360465c38a52726d26b2452470ea931"

DEFAULT_FIELDS: dict[str, tuple[str, ...]] = {
    "S1": ("geographic",),
    "S2": ("temporal",),
    "S3": ("contributors",),
    "S4": ("subjects",),
    "S5": ("ethics",),
    "H1": ("methods",),
    "H2": ("contributor_pid", "contributor_orcid"),
    "H3": ("org_pid",),
    "H4": ("references",),
    "H5": ("description",),
    "A1": ("access_status",),
    "A2": ("license",),
    "A3": ("license",),
    "A4": ("access_status", "embargo_date"),
    "A5": ("formats", "files"),
    "E1": ("related_publication",),
    "E2": ("related_data",),
    "E3": ("funding",),
    "E4": ("version",),
    "E5": ("community_standard",),
    "R1": ("files", "wiki_pointers"),
    "R2": ("files", "linked_code_repositories"),
    "R3": ("files", "declared_manifests"),
    "R4": ("files", "archive_members"),
    "R5": ("files",),
}

SOURCE_URIS = {
    "clinicaltrials": "https://clinicaltrials.gov/api/v2/studies",
    "dryad": "https://datadryad.org/api/v2/datasets",
    "edi": "https://pasta.lternet.edu/package/eml",
    "figshare": "https://api.figshare.com/v2/articles",
    "geo": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds",
    "nasa": "https://data.nasa.gov/api/3/action/package_search",
    "openaire": "https://graph.openaire.eu/",
    "openneuro": "https://openneuro.org/crn/graphql",
    "osf": "https://api.osf.io/v2/",
    "sra": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=bioproject",
    "zenodo": "https://zenodo.org/api/records",
}

_EMPTY_TEXT = {"", "[]", "{}", "null", "none", "n/a", "unknown"}
_DOI_RE = re.compile(r"(?:https?://doi\.org/|doi:)?10\.\d{4,9}/\S+", re.I)
_ROLE_RE = re.compile(
    r"\b(credit|principal investigator|\bpi\b|data collector|curator|maintainer|"
    r"steward|editor|project manager|supervisor|contributor(?:type| role)?)\b",
    re.I,
)
_METHOD_RE = re.compile(
    r"\b(method|protocol|procedure|collected|measured|assay|sequenc|survey|"
    r"experiment|sample|participant|acquisition|preprocess|analysis|rna[- ]?seq|"
    r"mri|fmri|eeg)\b",
    re.I,
)
_PERSON_PID_RE = re.compile(
    r"(?:orcid\.org|isni\.org|researcherid\.com|scopus\.com/authid|"
    r"viaf\.org|loop\.frontiersin\.org/people)/",
    re.I,
)
_ORG_PID_RE = re.compile(
    r"(?:ror\.org/|grid\.ac/|isni\.org/|doi\.org/10\.13039/|"
    r"ringgold(?:\.com|[-:/]))",
    re.I,
)
_GENERIC_STANDARD_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?schema\.org/?(?:dataset)?$|^dataset$",
    re.I,
)
_ETHICS_FORMS = (
    (re.compile(r"\b(irb|institutional review board|ethics? (?:approval|committee|statement|board))\b", re.I), "S5.ethics-irb"),
    (re.compile(r"\b(informed )?consent\b", re.I), "S5.consent"),
    (re.compile(r"\b(data[- ]use agreement|dua)\b", re.I), "S5.data-use-agreement"),
    (re.compile(r"\b(sensitive data|de-?identif|privacy|confidential)\b", re.I), "S5.sensitive-data-note"),
    (re.compile(r"\b(no ethics approval|required no approval|not applicable)\b", re.I), "S5.no-approval-required"),
)


@dataclass(frozen=True)
class CompatibilityProfile:
    repository_id: str
    id_col: str
    supported_signals: frozenset[str]
    complete_signals: frozenset[str]
    columns: tuple[str, ...]
    field_map: Mapping[str, tuple[str, ...]]
    source_uri: str
    observed_at: str
    not_evaluable_signals: frozenset[str] = frozenset()
    form_map: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    binary_signals: frozenset[str] = frozenset()
    r_source_complete: bool = False
    policy_sha256: Optional[str] = None


def _semantic_policy_sha256(document: Mapping[str, Any]) -> str:
    semantic_document = {
        key: value for key, value in document.items() if key != "fingerprints"
    }
    payload = json.dumps(
        semantic_document,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def load_compatibility_policy(path: Optional[Path] = None) -> dict[str, Any]:
    policy_path = Path(path) if path is not None else POLICY_PATH
    try:
        payload = policy_path.read_bytes()
        document = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InterpretabilityContractError(
            f"cannot load compatibility policy at {policy_path}: {exc}"
        ) from exc
    if path is None and hashlib.sha256(payload).hexdigest() != POLICY_FILE_SHA256:
        raise InterpretabilityContractError("compatibility policy bytes moved")
    identity = document.get("policy_contract", {})
    if (
        identity.get("version") != POLICY_VERSION
        or identity.get("rubric_version") != RUBRIC_VERSION
    ):
        raise InterpretabilityContractError("compatibility policy identity moved")
    semantic_sha256 = _semantic_policy_sha256(document)
    if semantic_sha256 != POLICY_SEMANTIC_SHA256:
        raise InterpretabilityContractError("compatibility policy semantics moved")
    if document.get("fingerprints", {}).get("semantic_policy_sha256") != semantic_sha256:
        raise InterpretabilityContractError("compatibility policy fingerprint moved")

    repositories = document.get("repositories")
    if not isinstance(repositories, list) or len(repositories) != 11:
        raise InterpretabilityContractError("compatibility policy must define 11 repositories")
    if sum(item.get("eligible_record_count", 0) for item in repositories) != 76_402_788:
        raise InterpretabilityContractError("compatibility eligibility universe moved")
    signal_set = set(SIGNAL_IDS)
    for repository in repositories:
        supported = set(repository.get("supported_signals", ()))
        not_evaluable = set(repository.get("always_not_evaluable_signals", ()))
        unsupported = set(repository.get("unsupported_signals", ()))
        complete = set(repository.get("complete_signals", ()))
        if supported | not_evaluable | unsupported != signal_set:
            raise InterpretabilityContractError(
                f"{repository.get('adapter_repository_id')} signal partition moved"
            )
        if supported & not_evaluable or supported & unsupported or not_evaluable & unsupported:
            raise InterpretabilityContractError(
                f"{repository.get('adapter_repository_id')} signal partition overlaps"
            )
        if not complete <= supported:
            raise InterpretabilityContractError(
                f"{repository.get('adapter_repository_id')} completeness exceeds support"
            )
        for signal_id, fields in repository.get("field_map", {}).items():
            if signal_id not in supported or not isinstance(fields, dict) or not fields:
                raise InterpretabilityContractError(
                    f"{repository.get('adapter_repository_id')} field map moved"
                )
            for forms in fields.values():
                if not set(forms) <= accepted_form_ids(signal_id):
                    raise InterpretabilityContractError(
                        f"{repository.get('adapter_repository_id')} maps an unapproved {signal_id} form"
                    )
    return document


def profile_for(repository_id: str) -> CompatibilityProfile:
    repository = next(
        (
            item
            for item in load_compatibility_policy()["repositories"]
            if item["adapter_repository_id"] == repository_id
        ),
        None,
    )
    if repository is None:
        raise KeyError(f"unknown compatibility repository {repository_id!r}")
    field_map = {
        signal_id: tuple(fields)
        for signal_id, fields in repository["field_map"].items()
    }
    form_map: dict[str, dict[str, str]] = {}
    for signal_id, fields in repository["field_map"].items():
        for field_name, forms in fields.items():
            if len(forms) == 1:
                form_map.setdefault(signal_id, {})[field_name] = forms[0]
    for signal_id, form_id in repository["binary_signal_form_map"].items():
        field_name = next(iter(repository["field_map"][signal_id]))
        form_map.setdefault(signal_id, {})[field_name] = form_id

    return CompatibilityProfile(
        repository_id=repository["adapter_repository_id"],
        id_col=repository["id_col"],
        supported_signals=frozenset(repository["supported_signals"]),
        complete_signals=frozenset(repository["complete_signals"]),
        not_evaluable_signals=frozenset(
            repository["always_not_evaluable_signals"]
        ),
        columns=tuple(repository["columns"]),
        field_map=field_map,
        source_uri=repository["source_uri"],
        observed_at=repository["observed_at"],
        form_map=form_map,
        binary_signals=frozenset(repository["binary_signals"]),
        r_source_complete=repository["r_source_complete"],
        policy_sha256=POLICY_FILE_SHA256,
    )


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().casefold() not in _EMPTY_TEXT
    return True


def _source_observed(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().casefold() not in {"", "null", "none", "n/a", "unknown"}
    return True


def _values(row: Mapping[str, Any], fields: Sequence[str]) -> list[tuple[str, Any]]:
    return [(field, row[field]) for field in fields if field in row]


def _flatten(value: Any) -> list[Any]:
    return flatten_values(value)


def _text(value: Any) -> str:
    return " ".join(normalize_text(item) for item in _flatten(value)).strip()


def _match(
    *,
    form_id: str,
    profile: CompatibilityProfile,
    locator: str,
    matched: bool,
    note: str,
    kind: str = "source_field",
) -> RuleMatch:
    return RuleMatch(
        form_id=form_id,
        source=profile.source_uri,
        locator=locator,
        matched=matched,
        kind=kind,
        observed_at=profile.observed_at,
        note=note,
    )


def _geographic(value: Any, locator: str) -> tuple[bool, str, str]:
    if isinstance(value, Mapping) and any(
        key.casefold() in {"latitude", "longitude", "lat", "lon", "bbox", "coordinates"}
        for key in value
    ):
        return True, "S1.coordinates", "structured coordinates or bounding box"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if any(isinstance(item, (int, float)) for item in value):
            return bool(value), "S1.coordinates", "coordinate sequence"
    text = _text(value)
    present = (
        len(text) >= 3
        and any(character.isalpha() for character in text)
        and text.casefold() not in _EMPTY_TEXT
    )
    return present, "S1.place", "named geographic coverage"


def _ethics(value: Any) -> tuple[bool, str, str]:
    text = _text(value)
    for pattern, form_id in _ETHICS_FORMS:
        if pattern.search(text):
            return True, form_id, "recognized ethics or sensitivity statement"
    return False, "S5.ethics-irb", "no recognized ethics equivalence form"


def _person_pid(value: Any) -> tuple[bool, str, str]:
    text = _text(value).casefold()
    if "orcid" in text or re.search(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dx]\b", text):
        return True, "H2.orcid", "ORCID-form person identifier"
    if "isni" in text:
        return True, "H2.isni", "ISNI-form person identifier"
    if _PERSON_PID_RE.search(text):
        return True, "H2.recognized-person-pid", "recognized persistent person identifier URI"
    return False, "H2.recognized-person-pid", "plain person text is not a persistent identifier"


def _contributor_role(value: Any) -> tuple[bool, str, str]:
    decoded = decode_json_value(value)
    if isinstance(decoded, Sequence) and not isinstance(decoded, (str, bytes, bytearray)):
        rows = list(decoded)
    else:
        rows = [decoded]
    if any(
        isinstance(row, Mapping)
        and any(
            key.casefold() in {"role", "roles", "contributortype", "contributor_type"}
            and _present(item)
            for key, item in row.items()
        )
        for row in rows
    ):
        return True, "S3.contributor-type", "structured contributor type or role"
    text = _text(value)
    if _ROLE_RE.search(text):
        return True, "S3.role-label", "recognized contributor role label"
    return False, "S3.role-label", "bare creator or author list has no role evidence"


def _org_pid(value: Any) -> tuple[bool, str, str]:
    text = _text(value).casefold()
    for token, form_id in (
        ("ror.org/", "H3.ror"),
        ("grid.", "H3.grid"),
        ("ringgold", "H3.ringgold"),
        ("doi.org/10.13039/", "H3.crossref-funder-id"),
    ):
        if token in text:
            return True, form_id, f"recognized {token.rstrip('/')} organization identifier"
    if _ORG_PID_RE.search(text):
        return True, "H3.resolved-affiliation-pid", "source-backed resolved organization identifier"
    return False, "H3.resolved-affiliation-pid", "plain affiliation text is not a persistent identifier"


def _access_open(value: Any) -> tuple[Optional[bool], str]:
    if isinstance(value, bool):
        return value, "boolean public/open flag"
    normalized = _text(value).casefold().replace("_", " ")
    if normalized in {"open", "open access", "public", "public access", "publicly available", "available now"}:
        return True, f"normalized access state is {normalized}"
    if normalized in {"closed", "controlled", "embargoed", "restricted"}:
        return False, f"normalized access state is {normalized}"
    return None, "access value is outside the recognized vocabulary"


def _standard_form(value: Any) -> str:
    text = _text(value).casefold()
    if any(token in text for token in ("bids", "miame", "minseqe", "cdisc", "darwin core", "dicom", "isa-tab")):
        return "E5.domain-standard"
    if "datacite" in text or "metadata profile" in text:
        return "E5.metadata-profile"
    return "E5.repository-standard"


def _form_for_field(
    profile: CompatibilityProfile,
    signal_id: str,
    field_name: str,
    fallback: str,
) -> str:
    return profile.form_map.get(signal_id, {}).get(field_name, fallback)


def _method_is_substantive(value: Any) -> bool:
    text = _text(value)
    if len(text) < 6 or text.casefold() in _EMPTY_TEXT:
        return False
    return bool(_METHOD_RE.search(text) or len(text) >= 24)


def _document_data(row: Mapping[str, Any]) -> bool:
    text = _text(
        row.get("resource_type")
        or row.get("record_type")
        or row.get("object_type")
    ).casefold()
    return text in {
        "document data",
        "text corpus",
        "questionnaire",
        "survey instrument",
        "scanned document dataset",
    }


def _classify_non_r(
    signal_id: str,
    field_name: str,
    value: Any,
    profile: CompatibilityProfile,
    row: Mapping[str, Any],
) -> tuple[Optional[bool], RuleMatch]:
    locator = field_name
    present = _present(value)
    form_id = {
        "S2": "S2.collection-period",
        "S3": "S3.role-label",
        "S4": "S4.keyword-tag" if "keyword" in locator else "S4.subject",
        "H1": "H1.methodology-field",
        "H4": "H4.reference-list",
        "H5": "H5.substantive-description",
        "A1": "A1.open-access-field",
        "A2": "A2.license-name",
        "A3": "A3.other-open-reuse-license",
        "A4": "A4.available-now",
        "A5": "A5.open-data-file",
        "E1": "E1.article-doi" if _DOI_RE.search(_text(value)) else "E1.publication-relation",
        "E2": "E2.data-relation",
        "E3": "E3.funding-statement",
        "E4": "E4.version-field",
        "E5": _standard_form(value),
    }.get(signal_id, f"{signal_id}.subject")
    form_id = _form_for_field(profile, signal_id, field_name, form_id)
    note = f"{signal_id} approved native equivalence form"
    kind = "source_field"

    if signal_id == "S1":
        present, form_id, note = _geographic(value, locator)
    elif signal_id == "S2" and any(
        token in locator.casefold() for token in ("publication_date", "release_date", "metadata_created", "pub_date")
    ):
        present = False
        note = "bare publication or metadata date is not temporal coverage"
        kind = "detector"
    elif signal_id == "S3":
        present, form_id, note = _contributor_role(value)
        kind = "detector"
    elif signal_id == "S5":
        present, form_id, note = _ethics(value)
        kind = "detector"
    elif signal_id == "H2":
        configured_form = profile.form_map.get(signal_id, {}).get(field_name)
        if isinstance(value, bool) and configured_form:
            present, form_id, note = (
                value,
                configured_form,
                "audited source flag proves a recognized person identifier",
            )
        else:
            present, form_id, note = _person_pid(value)
        kind = "detector"
    elif signal_id == "H3":
        configured_form = profile.form_map.get(signal_id, {}).get(field_name)
        if isinstance(value, bool) and configured_form:
            present, form_id, note = (
                value,
                configured_form,
                "audited source flag proves a resolved organization identifier",
            )
        else:
            present, form_id, note = _org_pid(value)
        kind = "detector"
    elif signal_id == "H1":
        present = _method_is_substantive(value)
        note = "method or procedure content is substantive"
        kind = "detector"
    elif signal_id == "H5":
        present = description_is_substantive(value)
        note = "markup-normalized description has at least 100 meaningful characters"
        kind = "detector"
    elif signal_id == "A1":
        present, note = _access_open(value)
        kind = "detector"
    elif signal_id == "A2":
        present = license_is_clear(value)
        resolution = resolve_license(value)
        note = f"recognized license {resolution[0]}" if resolution else "unrecognized or unspecified license"
        kind = "detector"
    elif signal_id == "A3":
        present = license_is_permissive(value)
        resolution = resolve_license(value)
        if resolution:
            license_id, classification = resolution
            if license_id.startswith("cc-zero") or license_id.startswith("cc0"):
                form_id = "A3.cc0"
            elif license_id.startswith("cc-by"):
                form_id = "A3.cc-by"
            elif license_id == "us-pd":
                form_id = "A3.public-domain"
            elif license_id in {"apache-2.0", "bsd-2-clause", "bsd-3-clause", "mit", "isc"}:
                form_id = "A3.osi-license"
            note = f"recognized {classification} license {license_id}"
        else:
            if present:
                form_id = "A3.other-open-reuse-license"
                note = "source vocabulary explicitly classifies the license as open reuse"
            else:
                note = "license cannot be classified for open reuse"
        kind = "detector"
    elif signal_id == "A4":
        access = row.get("access_status", row.get("access_right"))
        embargo = row.get("embargo_date")
        present = embargo_is_inactive(
            access_status=access,
            embargo_date=embargo,
            observed_at=profile.observed_at,
        )
        if embargo and present is True:
            form_id = "A4.past-embargo-date"
        elif access and normalize_text(access).casefold() in {"open", "public", "open access", "public access"}:
            form_id = "A4.available-now"
        note = "embargo evaluated as of the source observation timestamp"
        kind = "detector"
    elif signal_id == "A5":
        present = has_open_data_format(value, document_data=_document_data(row))
        if field_name in {"formats", "file_format", "declared_formats"}:
            form_id = _form_for_field(
                profile, signal_id, field_name, "A5.declared-open-data-format"
            )
        elif _document_data(row) and "pdf" in _text(value).casefold():
            form_id = "A5.document-data-pdf"
        note = "at least one source-backed open data format"
        kind = "detector"
    elif signal_id == "E5" and _GENERIC_STANDARD_RE.fullmatch(_text(value).strip()):
        present = False
        note = "generic schema.org Dataset typing is not community-standard compliance"
        kind = "detector"

    form_id = _form_for_field(profile, signal_id, field_name, form_id)
    return present, _match(
        form_id=form_id,
        profile=profile,
        locator=locator,
        matched=present is True,
        note=note,
        kind=kind,
    )


def _r_decisions(row: Mapping[str, Any], profile: CompatibilityProfile) -> dict[str, RuleDecision]:
    try:
        from .tier1_score_r import evaluate_r
    except ImportError as exc:  # pragma: no cover - installation failure
        raise RuntimeError("portable R rules are unavailable") from exc

    filenames = row.get("files")
    complete_file_surface = R_SIGNALS.intersection(profile.supported_signals).issubset(
        profile.complete_signals
    )
    source_observed = (
        profile.r_source_complete
        or bool(_flatten(filenames))
        or (complete_file_surface and "files" in row)
    )
    evaluated = evaluate_r(
        filenames,
        source_observed=source_observed,
        wiki_pointers=row.get("wiki_pointers") or (),
        linked_code_repositories=row.get("linked_code_repositories") or (),
        declared_manifests=row.get("declared_manifests") or (),
        archive_members=row.get("archive_members"),
    )
    decisions: dict[str, RuleDecision] = {}
    for signal_id in sorted(R_SIGNALS):
        result = evaluated[signal_id]
        if result["state"] != "present":
            decisions[signal_id] = RuleDecision(result["state"])
            continue
        receipts = tuple(
            _match(
                form_id=result["form_id"],
                profile=profile,
                locator=locator,
                matched=True,
                note=result["rule_id"],
                kind="source_file" if not locator.startswith("http") else "api_response",
            )
            for locator in result["evidence_locators"]
        )
        decisions[signal_id] = decide(
            signal_id, receipts, observability="complete"
        )
    return decisions


def compatibility_decisions(
    row: Mapping[str, Any],
    profile: CompatibilityProfile,
) -> "OrderedDict[str, RuleDecision]":
    """Evaluate one normalized rich record under policy contract 2.0.0."""

    decisions: "OrderedDict[str, RuleDecision]" = OrderedDict(
        (signal_id, RuleDecision("unsupported")) for signal_id in SIGNAL_IDS
    )
    for signal_id in profile.not_evaluable_signals:
        decisions[signal_id] = RuleDecision("not_evaluable")
    non_binary_r = (profile.supported_signals & R_SIGNALS) - profile.binary_signals
    r_decisions = _r_decisions(row, profile) if non_binary_r else {}

    for signal_id in SIGNAL_IDS:
        if signal_id not in profile.supported_signals:
            continue
        if signal_id in R_SIGNALS and signal_id not in profile.binary_signals:
            decisions[signal_id] = r_decisions[signal_id]
            continue
        fields = profile.field_map.get(signal_id, DEFAULT_FIELDS[signal_id])
        values = _values(row, fields)
        if not values:
            decisions[signal_id] = RuleDecision("source_missing")
            continue
        if signal_id in profile.binary_signals:
            # Audited binary snapshots use NULL to distinguish a collection or
            # wrapper that cannot be evaluated from an evaluable negative.
            if all(value is None for _, value in values):
                decisions[signal_id] = RuleDecision("not_evaluable")
                continue
            positive = []
            for field_name, value in values:
                form_id = profile.form_map.get(signal_id, {}).get(field_name)
                if not form_id:
                    raise ValueError(
                        f"{profile.repository_id} binary signal {signal_id} lacks an approved form mapping"
                    )
                positive.append(
                    _match(
                        form_id=form_id,
                        profile=profile,
                        locator=field_name,
                        matched=value in (1, True),
                        note="source-derived binary evidence flag",
                        kind="detector",
                    )
                )
            decisions[signal_id] = decide(
                signal_id,
                positive,
                observability=(
                    "complete" if signal_id in profile.complete_signals else "source_missing"
                ),
            )
            continue

        classification_values = values
        if signal_id == "A4":
            classification_values = [
                next(
                    (
                        pair
                        for pair in values
                        if pair[0] in {"access_status", "access_right"}
                    ),
                    values[0],
                )
            ]
        classified = [
            _classify_non_r(signal_id, field_name, value, profile, row)
            for field_name, value in classification_values
        ]
        observed_values = any(_source_observed(value) for _, value in values)
        if signal_id == "A5" and not profile.r_source_complete:
            observed_values = any(
                _source_observed(value)
                and (field_name != "files" or bool(_flatten(value)))
                for field_name, value in values
            )
        if any(matched is True for matched, _ in classified):
            decisions[signal_id] = decide(
                signal_id,
                [observation for _, observation in classified],
                observability=(
                    "complete" if signal_id in profile.complete_signals else "source_missing"
                ),
            )
            continue
        if any(matched is None for matched, _ in classified):
            decisions[signal_id] = RuleDecision(
                "not_evaluable"
                if signal_id in profile.complete_signals or observed_values
                else "source_missing"
            )
            continue
        observability = "complete" if (
            signal_id in profile.complete_signals or observed_values
        ) else "source_missing"
        decisions[signal_id] = decide(
            signal_id,
            [observation for _, observation in classified],
            observability=observability,
        )
    return decisions


def compatibility_scorer(profile: CompatibilityProfile) -> RepoScorer:
    return RepoScorer(
        kind="medium-broad-compatibility",
        id_col=profile.id_col,
        columns=list(profile.columns),
        builder=lambda row: compatibility_decisions(row, profile),
        policy_version=POLICY_VERSION,
        emit_evidence=True,
        rubric_version=RUBRIC_VERSION,
        supported_signals=profile.supported_signals,
        policy_sha256=profile.policy_sha256,
    )
