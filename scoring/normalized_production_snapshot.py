"""Conservative SHARE 2.0 adapter for flattened production snapshots.

The normalized ShareScore ``records`` transport is intentionally treated as a
lossy source. A retained field may provide positive or explicit-negative
evidence only when the pinned repository policy says it still proves the
rubric decision. Importer defaults, missing raw files, legacy scores, and
outcome counts never become scoring evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .result_contract import (
    RESULT_CONTRACT_FILE_SHA256,
    TERMINAL_STATES,
    ScoreResultContractError,
    build_canonical_result,
)
from .share2_candidate import (
    EXPECTED_MANIFEST_SHA256,
    EXPECTED_RUBRIC_VERSION,
    IMPLEMENTATION_VERSION,
    candidate_signal_ids,
    load_candidate_manifest,
    load_result_contract_schema,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_SCHEMA_FILENAME = "normalized-production-snapshot-1.0.0.json"
SOURCE_SCHEMA_PATH = PROJECT_ROOT / "contracts" / SOURCE_SCHEMA_FILENAME
SOURCE_SCHEMA_NAME = "sharescore-normalized-production-snapshot"
SOURCE_SCHEMA_VERSION = "1.0.0"
SOURCE_SCHEMA_SHA256 = (
    "59a0c98aea60bc819bc1e161a5ac6382b11fe208ae84b64ef2e80813796e98e6"
)
SOURCE_STREAM_FORMAT = "postgres-psql-row-to-json-text-jsonl-v1"
SOURCE_STREAM_TRANSPORT = {
    "name": "postgres-psql-row-to-json-text-jsonl",
    "version": "1.0.0",
    "client": "psql",
    "required_options": [
        "-X",
        "-q",
        "-A",
        "-t",
        "-P pager=off",
        "-v ON_ERROR_STOP=1",
    ],
    "client_encoding": "UTF8",
    "projection": "row_to_json(r)::text",
    "order_by": 'r.id COLLATE "C" ASC',
    "id_order": "utf8-bytewise-v1",
    "headers": False,
    "footers": False,
    "copy_text_encoding": False,
}

SOURCE_AUDIT_FILENAME = "normalized-production-source-audit-1.0.0.json"
SOURCE_AUDIT_PATH = PROJECT_ROOT / "contracts" / SOURCE_AUDIT_FILENAME
SOURCE_AUDIT_NAME = "sharescore-normalized-production-source-audit"
SOURCE_AUDIT_VERSION = "1.0.0"
SOURCE_AUDIT_SHA256 = "f736cffe465f8f9a558b4cfde08ebee7b8bcc69c8617a446a7a547fa03452659"

POLICY_FILENAME = "normalized-production-policies-1.0.0.json"
POLICY_PATH = PROJECT_ROOT / "contracts" / POLICY_FILENAME
POLICY_NAME = "sharescore-normalized-production-policies"
POLICY_VERSION = "1.0.0"
POLICY_SHA256 = "6c9f5ceb5c02bbf71b91ac888f902369265beaa420b014f06e4270ac9eaba2fa"

OPEN_MAPPING_REGISTRY_FILENAME = "openaire-open-mapping-registry-1.0.0.json"
OPEN_MAPPING_REGISTRY_PATH = PROJECT_ROOT / "contracts" / OPEN_MAPPING_REGISTRY_FILENAME
OPEN_MAPPING_REGISTRY_NAME = "sharescore-openaire-open-mapping-registry"
OPEN_MAPPING_REGISTRY_VERSION = "1.0.0"
OPEN_MAPPING_REGISTRY_SHA256 = (
    "e3eaae114b03d5235734c2b30facc4ca417949b5f1dce59f8b7d4a36e79da348"
)

PLEDGE_MAPPING_RECEIPT_FILENAME = "share-pledge-mapping-receipt-1.0.0.json"
PLEDGE_MAPPING_RECEIPT_PATH = (
    PROJECT_ROOT / "contracts" / PLEDGE_MAPPING_RECEIPT_FILENAME
)
PLEDGE_MAPPING_RECEIPT_NAME = "share-pledge-mapping-receipt"
PLEDGE_MAPPING_RECEIPT_VERSION = "1.0.0"
PLEDGE_MAPPING_RECEIPT_SHA256 = (
    "5f5d759342b3b7d3b5a390aaabc3b714a84e077660961a558425b9f9dea246dc"
)
PLEDGE_VERSION = "2.0.0-beta.1"

ADAPTER_NAME = "normalized-production-snapshot"
ADAPTER_VERSION = "1.1.0"
RECORD_SCORES_FORMAT = "record-scores-csv-v1"
ALL_SIGNAL_MASK = (1 << 25) - 1
STATUS_CODES = {
    "scored": 1,
    "unsupported": 2,
    "not_evaluable": 3,
    "failed": 4,
}
FROZEN_ZENODO_DETECTOR_SHA256 = (
    "d55fee8df3eb7729364ca098831d8640dc790f587ff1528abd1935126b98c1e7"
)

REPOSITORY_IDS = (
    "clinicaltrials",
    "dryad",
    "edi",
    "figshare",
    "geo",
    "nasa",
    "openaire",
    "openneuro",
    "osf",
    "sra",
    "zenodo",
)

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_OVERALL_DESIGN = re.compile(r"\boverall\s+design\s*:\s*(.*)$", re.I | re.S)
_OPENNEURO_VERSION = re.compile(
    r"^10\.18112/openneuro\.ds\d+\.v\d+\.\d+\.\d+(?:[?#].*)?$",
    re.I,
)
_DESCRIPTION_PLACEHOLDER = re.compile(
    r"^(?:(?:n/?a|none|unknown|no description)(?:[\s,;|.-]+|$))+$",
    re.I,
)

# Copied from the frozen detector asset pinned in the policy manifest. CC-BY-NC
# is intentionally absent: it bars commercial derivatives and is not open for
# unrestricted reuse under this binary decision.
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
    "cc by": "cc-by-4.0",
    "cc by 4.0": "cc-by-4.0",
    "cc by nc": "cc-by-nc-4.0",
    "cc by nc 4.0": "cc-by-nc-4.0",
    "cc by nc nd": "cc-by-nc-nd-4.0",
    "cc by nc sa": "cc-by-nc-sa-4.0",
    "cc by nd": "cc-by-nd-4.0",
    "cc by sa": "cc-by-sa-4.0",
    "cc0": "cc-zero",
    "creative commons zero": "cc-zero",
    "gplv2": "gpl-2.0",
    "gplv3": "gpl-3.0",
}
_CREATIVE_COMMONS_URL = re.compile(
    r"creativecommons\.org/(?:publicdomain/zero|licenses/"
    r"(by(?:-nc)?(?:-nd|-sa|-nc-nd|-nc-sa)?))/(\d\.\d)",
    re.I,
)

_ACCESS_ALIASES = {
    "open access": "open",
    "open_access": "open",
    "public access": "public",
    "publicly available": "public",
}
_ACCESS_STATES = {
    "open",
    "public",
    "embargoed",
    "restricted",
    "closed",
    "controlled",
}

_OPEN_MAPPING_SCOPE_REPOSITORY = "openaire"

_GEO_CONTROLLED_SUBJECTS = (
    "expression profiling",
    "genome binding/occupancy profiling",
    "genome variation profiling",
    "methylation profiling",
    "non-coding rna profiling",
    "protein profiling",
    "snp genotyping",
    "third-party reanalysis",
)


class NormalizedProductionContractError(ValueError):
    """Pinned source schema or policy bytes are invalid or have moved."""


class NormalizedRecordError(ValueError):
    """One normalized production record does not satisfy the source boundary."""


def _require_contract(condition: bool, message: str) -> None:
    if not condition:
        raise NormalizedProductionContractError(message)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _load_pinned_json(
    path: Path,
    expected_sha256: str,
    label: str,
) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise NormalizedProductionContractError(
            f"cannot load {label} at {path}: {exc}"
        ) from exc
    digest = hashlib.sha256(payload).hexdigest()
    _require_contract(
        digest == expected_sha256,
        f"{label} bytes moved; expected {expected_sha256}, got {digest}",
    )
    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NormalizedProductionContractError(
            f"{label} is not valid UTF-8 JSON: {exc}"
        ) from exc
    _require_contract(isinstance(document, dict), f"{label} must be an object")
    return document


def _normalize_exact_mapping_source(value: str) -> str:
    """Normalize only case and whitespace before an exact registry lookup."""

    return _WS.sub(" ", value.strip().casefold())


@lru_cache(maxsize=1)
def load_open_mapping_registry() -> dict[str, Any]:
    """Load and verify the audited OpenAIRE exact-mapping registry."""

    registry = _load_pinned_json(
        OPEN_MAPPING_REGISTRY_PATH,
        OPEN_MAPPING_REGISTRY_SHA256,
        "OpenAIRE open-mapping registry",
    )
    contract = registry.get("registry_contract")
    _require_contract(
        contract
        == {
            "name": OPEN_MAPPING_REGISTRY_NAME,
            "version": OPEN_MAPPING_REGISTRY_VERSION,
            "source_snapshot_ref": "azure-restored-records-2026-07-14",
            "audit_date": "2026-07-15",
            "match_mode": "normalized-exact-only",
            "normalization": {
                "case": "unicode-casefold",
                "whitespace": "strip-and-collapse",
                "punctuation": "preserved",
                "url_query_and_fragment": "preserved",
            },
            "approved_access_alias_count": 1,
            "approved_license_alias_count": 34,
            "approved_license_observed_records": 740_112,
            "preexisting_legacy_match_records": 57,
            "newly_recognized_license_records": 740_055,
            "projected_not_evaluable_records_rescued": 740_940,
            "governance_values_are_mappings": False,
        },
        "OpenAIRE open-mapping registry identity moved",
    )

    access_aliases = registry.get("access_aliases")
    license_aliases = registry.get("license_aliases")
    excluded_values = registry.get("excluded_license_values")
    _require_contract(
        isinstance(access_aliases, list) and len(access_aliases) == 1,
        "OpenAIRE access alias count moved",
    )
    _require_contract(
        isinstance(license_aliases, list) and len(license_aliases) == 34,
        "OpenAIRE license alias count moved",
    )
    _require_contract(
        isinstance(excluded_values, list) and len(excluded_values) == 11,
        "OpenAIRE excluded-value count moved",
    )

    access_sources = [item.get("source") for item in access_aliases]
    license_sources = [item.get("source") for item in license_aliases]
    excluded_sources = [item.get("source") for item in excluded_values]
    _require_contract(
        access_aliases[0]
        == {
            "source": "embargo",
            "canonical_id": "embargoed",
            "observed_records": 1_855,
            "current_not_evaluable_records_rescued": 885,
        },
        "OpenAIRE access alias moved",
    )
    _require_contract(
        all(
            isinstance(item, dict)
            and set(item)
            == {
                "scheme",
                "source",
                "canonical_id",
                "classification",
                "observed_records",
            }
            and isinstance(item["scheme"], str)
            and item["scheme"]
            and isinstance(item["source"], str)
            and _normalize_exact_mapping_source(item["source"]) == item["source"]
            and isinstance(item["canonical_id"], str)
            and re.fullmatch(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", item["canonical_id"])
            is not None
            and item["classification"] in {"permissive", "restrictive"}
            and isinstance(item["observed_records"], int)
            and not isinstance(item["observed_records"], bool)
            and item["observed_records"] > 0
            for item in license_aliases
        ),
        "OpenAIRE license aliases are malformed",
    )
    _require_contract(
        sum(item["observed_records"] for item in license_aliases) == 740_112,
        "OpenAIRE license alias record count moved",
    )
    _require_contract(
        all(
            isinstance(item, dict)
            and set(item) == {"source", "reason"}
            and isinstance(item["source"], str)
            and _normalize_exact_mapping_source(item["source"]) == item["source"]
            and isinstance(item["reason"], str)
            and item["reason"]
            for item in excluded_values
        ),
        "OpenAIRE excluded values are malformed",
    )
    _require_contract(
        len(set(access_sources)) == len(access_sources)
        and len(set(license_sources)) == len(license_sources)
        and len(set(excluded_sources)) == len(excluded_sources),
        "OpenAIRE mapping registry contains duplicate source values",
    )
    _require_contract(
        not (set(license_sources) & set(excluded_sources)),
        "OpenAIRE approved and excluded license values overlap",
    )
    return registry


@lru_cache(maxsize=1)
def _open_mapping_access_aliases() -> dict[str, str]:
    return {
        item["source"]: item["canonical_id"]
        for item in load_open_mapping_registry()["access_aliases"]
    }


@lru_cache(maxsize=1)
def _open_mapping_license_aliases() -> dict[str, tuple[str, str]]:
    return {
        item["source"]: (item["canonical_id"], item["classification"])
        for item in load_open_mapping_registry()["license_aliases"]
    }


@lru_cache(maxsize=1)
def _open_mapping_excluded_license_values() -> frozenset[str]:
    return frozenset(
        item["source"]
        for item in load_open_mapping_registry()["excluded_license_values"]
    )


@lru_cache(maxsize=1)
def load_source_schema() -> dict[str, Any]:
    """Load and verify the exact normalized snapshot JSON Schema."""

    schema = _load_pinned_json(
        SOURCE_SCHEMA_PATH, SOURCE_SCHEMA_SHA256, "normalized source schema"
    )
    identity = schema.get("x-source-schema")
    _require_contract(isinstance(identity, dict), "source schema identity is missing")
    _require_contract(
        identity.get("name") == SOURCE_SCHEMA_NAME,
        "source schema name moved",
    )
    _require_contract(
        identity.get("version") == SOURCE_SCHEMA_VERSION,
        "source schema version moved",
    )
    _require_contract(
        identity.get("streaming_transport") == SOURCE_STREAM_TRANSPORT,
        "source streaming transport moved",
    )
    record_schema = schema.get("$defs", {}).get("record")
    _require_contract(isinstance(record_schema, dict), "record schema is missing")
    _require_contract(
        record_schema.get("additionalProperties") is False,
        "record schema must reject unknown fields",
    )
    return schema


@lru_cache(maxsize=1)
def load_source_audit() -> dict[str, Any]:
    """Load the exact restored-snapshot transport and numeric-domain audit."""

    audit = _load_pinned_json(
        SOURCE_AUDIT_PATH, SOURCE_AUDIT_SHA256, "normalized source audit"
    )
    _require_contract(
        audit.get("audit_contract")
        == {
            "name": SOURCE_AUDIT_NAME,
            "version": SOURCE_AUDIT_VERSION,
            "snapshot_ref": "azure-restored-records-2026-07-14",
            "database_table": "records",
            "record_count": 76_402_788,
            "postgresql_version": "14.23",
            "observed_at": "2026-07-14",
        },
        "source audit identity moved",
    )
    probe = audit.get("streaming_transport_probe")
    _require_contract(
        isinstance(probe, dict)
        and probe.get("required_transport") == SOURCE_STREAM_FORMAT
        and probe.get("required_projection") == SOURCE_STREAM_TRANSPORT["projection"]
        and probe.get("required_order") == SOURCE_STREAM_TRANSPORT["order_by"]
        and probe.get("client_encoding") == SOURCE_STREAM_TRANSPORT["client_encoding"]
        and probe.get("headers") is False
        and probe.get("footers") is False,
        "source transport audit moved",
    )
    scan = audit.get("numeric_domain_scan")
    _require_contract(
        isinstance(scan, dict)
        and scan.get("negative_counts")
        == {
            "citation_count": 0,
            "views": 0,
            "download_count": 0,
            "impulse": 0,
            "age": 58,
        }
        and scan.get("non_finite_counts")
        == {
            "influence": 0,
            "stewardship_score": 0,
            "harmonization_score": 0,
            "access_score": 0,
            "engagement_score": 0,
            "non_reuse_score": 0,
            "reuse_score": 0,
            "share_score": 0,
        },
        "source numeric-domain audit moved",
    )
    return audit


@lru_cache(maxsize=1)
def load_pledge_mapping_receipt() -> dict[str, Any]:
    """Load the frozen cross-package pledge mapping projection."""

    receipt = _load_pinned_json(
        PLEDGE_MAPPING_RECEIPT_PATH,
        PLEDGE_MAPPING_RECEIPT_SHA256,
        "pledge mapping receipt",
    )
    contract = receipt.get("receipt_contract")
    _require_contract(
        contract
        == {
            "name": PLEDGE_MAPPING_RECEIPT_NAME,
            "version": PLEDGE_MAPPING_RECEIPT_VERSION,
            "pledge_version": PLEDGE_VERSION,
            "canonicalization": "json-sort-keys-v1",
        },
        "pledge mapping receipt identity moved",
    )
    repositories = receipt.get("repositories")
    _require_contract(
        isinstance(repositories, list)
        and tuple(item.get("id") for item in repositories) == REPOSITORY_IDS,
        "pledge mapping receipt repository order or IDs moved",
    )
    return receipt


@lru_cache(maxsize=1)
def load_policy_manifest() -> dict[str, Any]:
    """Load, verify, and cross-check all repository policies and ceilings."""

    policy = _load_pinned_json(POLICY_PATH, POLICY_SHA256, "repository policy")
    contract = policy.get("policy_contract")
    _require_contract(isinstance(contract, dict), "policy contract is missing")
    _require_contract(contract.get("name") == POLICY_NAME, "policy name moved")
    _require_contract(contract.get("version") == POLICY_VERSION, "policy version moved")
    _require_contract(
        contract.get("rubric_version") == EXPECTED_RUBRIC_VERSION,
        "policy rubric version moved",
    )
    _require_contract(
        contract.get("pledge_version") == PLEDGE_VERSION,
        "policy pledge version moved",
    )
    _require_contract(
        contract.get("pledge_mapping_receipt")
        == {
            "filename": PLEDGE_MAPPING_RECEIPT_FILENAME,
            "sha256": PLEDGE_MAPPING_RECEIPT_SHA256,
        },
        "policy pledge mapping receipt moved",
    )
    _require_contract(
        contract.get("source_audit_receipt")
        == {
            "filename": SOURCE_AUDIT_FILENAME,
            "sha256": SOURCE_AUDIT_SHA256,
        },
        "policy source audit receipt moved",
    )
    load_source_audit()
    _require_contract(
        contract.get("fixed_denominator") == 25
        and contract.get("points_per_signal") == 4,
        "policy score geometry moved",
    )
    schema_identity = policy.get("source_schema")
    _require_contract(
        schema_identity
        == {
            "name": SOURCE_SCHEMA_NAME,
            "version": SOURCE_SCHEMA_VERSION,
            "filename": SOURCE_SCHEMA_FILENAME,
        },
        "policy source-schema identity moved",
    )
    assets = policy.get("source_assets")
    _require_contract(isinstance(assets, list) and len(assets) == 1, "asset pin moved")
    _require_contract(
        assets[0].get("sha256") == FROZEN_ZENODO_DETECTOR_SHA256,
        "frozen detector asset hash moved",
    )

    signal_ids = set(candidate_signal_ids())
    receipt_by_id = {
        item["id"]: item for item in load_pledge_mapping_receipt()["repositories"]
    }
    rules = policy.get("rules")
    _require_contract(isinstance(rules, dict), "policy rules are missing")
    repositories = policy.get("repositories")
    _require_contract(isinstance(repositories, list), "repository policies are missing")
    ids = tuple(item.get("id") for item in repositories)
    _require_contract(ids == REPOSITORY_IDS, "repository policy order or IDs moved")
    for repository in repositories:
        repository_id = repository["id"]
        supported = repository.get("supported")
        not_evaluable = repository.get("not_evaluable")
        unsupported = repository.get("unsupported")
        _require_contract(
            isinstance(supported, dict)
            and isinstance(not_evaluable, list)
            and isinstance(unsupported, list),
            f"{repository_id} support partition is malformed",
        )
        partitions = (set(supported), set(not_evaluable), set(unsupported))
        _require_contract(
            not (
                partitions[0] & partitions[1]
                or partitions[0] & partitions[2]
                or partitions[1] & partitions[2]
            ),
            f"{repository_id} support partition overlaps",
        )
        _require_contract(
            set.union(*partitions) == signal_ids,
            f"{repository_id} support partition does not cover 25 signals",
        )
        unknown_rules = sorted(set(supported.values()) - set(rules))
        _require_contract(
            not unknown_rules,
            f"{repository_id} names unknown rule(s): {', '.join(unknown_rules)}",
        )
        receipt = receipt_by_id[repository_id]
        _require_contract(
            {
                "id": repository_id,
                "mapping_sha256": repository.get("pledge_mapping_sha256"),
                "supported": supported,
                "not_evaluable": not_evaluable,
                "unsupported": unsupported,
            }
            == receipt,
            f"{repository_id} policy diverges from the frozen pledge mapping receipt",
        )
        expected_ceiling = 4 * len(supported)
        _require_contract(
            repository.get("support_ceiling") == expected_ceiling,
            f"{repository_id} support ceiling must be {expected_ceiling}",
        )
    return policy


@lru_cache(maxsize=1)
def adapter_identity() -> dict[str, Any]:
    """Return the deterministic adapter identity and its semantic SHA-256."""

    policy = load_policy_manifest()
    load_source_schema()
    load_open_mapping_registry()
    identity = {
        "name": ADAPTER_NAME,
        "version": ADAPTER_VERSION,
        "source_schema": {
            "name": SOURCE_SCHEMA_NAME,
            "version": SOURCE_SCHEMA_VERSION,
            "sha256": SOURCE_SCHEMA_SHA256,
        },
        "policy": {
            "name": POLICY_NAME,
            "version": POLICY_VERSION,
            "sha256": POLICY_SHA256,
        },
        "open_mapping_registry": {
            "name": OPEN_MAPPING_REGISTRY_NAME,
            "version": OPEN_MAPPING_REGISTRY_VERSION,
            "sha256": OPEN_MAPPING_REGISTRY_SHA256,
            "scope_repository": _OPEN_MAPPING_SCOPE_REPOSITORY,
            "match_mode": "normalized-exact-only",
        },
        "source_audit": {
            "name": SOURCE_AUDIT_NAME,
            "version": SOURCE_AUDIT_VERSION,
            "sha256": SOURCE_AUDIT_SHA256,
        },
        "pledge_mapping_receipt": {
            "name": PLEDGE_MAPPING_RECEIPT_NAME,
            "version": PLEDGE_MAPPING_RECEIPT_VERSION,
            "pledge_version": PLEDGE_VERSION,
            "sha256": PLEDGE_MAPPING_RECEIPT_SHA256,
        },
        "rubric": {
            "version": EXPECTED_RUBRIC_VERSION,
            "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        },
        "result_contract": {
            "version": "1.0.0",
            "schema_sha256": RESULT_CONTRACT_FILE_SHA256,
        },
        "source_assets": [
            {
                "name": asset["name"],
                "revision": asset["revision"],
                "sha256": asset["sha256"],
            }
            for asset in policy["source_assets"]
        ],
    }
    return {
        **identity,
        "sha256": hashlib.sha256(_canonical_bytes(identity)).hexdigest(),
    }


def _repository_policies() -> dict[str, dict[str, Any]]:
    return {
        repository["id"]: repository
        for repository in load_policy_manifest()["repositories"]
    }


@lru_cache(maxsize=1)
def _signal_ids() -> tuple[str, ...]:
    return candidate_signal_ids()


@lru_cache(maxsize=1)
def _canonical_manifest() -> dict[str, Any]:
    """Load immutable aggregation dependencies once per worker process."""

    manifest = load_candidate_manifest()
    load_result_contract_schema()
    return manifest


def repository_policy(repository_id: str) -> dict[str, Any]:
    """Return one validated repository policy."""

    if not isinstance(repository_id, str):
        raise NormalizedRecordError("repository_id must be a string")
    normalized = repository_id.strip().lower()
    aliases = {
        "clinicaltrials.gov": "clinicaltrials",
        "clinicaltrials.gov/": "clinicaltrials",
        "environmental data initiative": "edi",
        "gene expression omnibus": "geo",
        "openneuro.org": "openneuro",
        "sequence read archive": "sra",
    }
    normalized = aliases.get(normalized, normalized)
    policy = _repository_policies().get(normalized)
    if policy is None:
        raise NormalizedRecordError(
            "unknown repository_id; expected one of " + ", ".join(REPOSITORY_IDS)
        )
    return policy


def _is_type(value: Any, type_name: str) -> bool:
    if type_name == "null":
        return value is None
    if type_name == "boolean":
        return type(value) is bool
    if type_name == "integer":
        return type(value) is int
    if type_name == "number":
        return (
            type(value) in {int, float}
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "array":
        return isinstance(value, list)
    return False


def validate_normalized_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one record against the exact pinned flattened vocabulary."""

    if not isinstance(record, Mapping):
        raise NormalizedRecordError("record must be an object")
    if any(not isinstance(key, str) for key in record):
        raise NormalizedRecordError("record field names must be strings")

    schema = load_source_schema()
    record_schema = schema["$defs"]["record"]
    properties = record_schema["properties"]
    unknown = sorted(set(record) - set(properties))
    if unknown:
        raise NormalizedRecordError(
            "record contains unknown field(s): " + ", ".join(unknown)
        )
    missing = sorted(set(record_schema["required"]) - set(record))
    if missing:
        raise NormalizedRecordError(
            "record is missing required field(s): " + ", ".join(missing)
        )

    for field, value in record.items():
        field_schema = properties[field]
        if "$ref" in field_schema:
            ref_name = field_schema["$ref"].rsplit("/", 1)[-1]
            field_schema = schema["$defs"][ref_name]
        if "oneOf" in field_schema:
            allowed_types = [item.get("type") for item in field_schema["oneOf"]]
        else:
            allowed_types = field_schema.get("type")
        if isinstance(allowed_types, str):
            allowed_types = [allowed_types]
        if not isinstance(allowed_types, list) or not any(
            _is_type(value, type_name) for type_name in allowed_types
        ):
            expected = " or ".join(str(item) for item in allowed_types or [])
            raise NormalizedRecordError(
                f"record.{field} must be {expected}; got {type(value).__name__}"
            )
        array_schema = field_schema
        if "oneOf" in field_schema:
            array_schema = next(
                (item for item in field_schema["oneOf"] if item.get("type") == "array"),
                {},
            )
        if isinstance(value, list):
            item_type = array_schema.get("items", {}).get("type")
            if item_type and any(not _is_type(item, item_type) for item in value):
                raise NormalizedRecordError(f"record.{field} items must be {item_type}")

    for identity_field in ("id", "repository"):
        if not record[identity_field].strip():
            raise NormalizedRecordError(f"record.{identity_field} must be non-empty")
    for outcome_field in ("views", "download_count", "citation_count"):
        value = record.get(outcome_field)
        if value is not None and value < 0:
            raise NormalizedRecordError(
                f"record.{outcome_field} must be non-negative when present"
            )
    return dict(record)


def _receipt(
    *,
    kind: str,
    locator: str,
    note: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "source": ADAPTER_NAME,
        "locator": locator,
        "note": note,
    }


def _decision(
    state: str,
    *,
    locator: str,
    note: str,
    kind: str = "source_field",
) -> dict[str, Any]:
    if state not in TERMINAL_STATES:
        raise NormalizedProductionContractError(f"unknown terminal state {state}")
    return {
        "state": state,
        "evidence": [_receipt(kind=kind, locator=locator, note=note)],
    }


def _missing(record: Mapping[str, Any], field: str) -> bool:
    value = record.get(field)
    return (
        field not in record
        or value is None
        or (isinstance(value, str) and not value.strip())
        or (isinstance(value, list) and not value)
    )


def _normalize_text(value: str) -> str:
    return _WS.sub(" ", _TAG.sub(" ", value)).strip()


def _source_missing(field: str, rule_id: str) -> dict[str, Any]:
    return _decision(
        "source_missing",
        locator=field,
        note=f"{rule_id}: normalized source field is missing",
    )


def _description_substantive(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del repository_id, signal_id
    field = "description"
    if _missing(record, field):
        return _source_missing(field, "description.substantive.v1")
    normalized = _normalize_text(record[field])
    placeholder = _DESCRIPTION_PLACEHOLDER.fullmatch(normalized) is not None
    length = len(normalized)
    state = "present" if length >= 100 and not placeholder else "absent"
    return _decision(
        state,
        locator=field,
        note=(
            "description.substantive.v1: HTML-stripped normalized length is "
            f"{length}; threshold is 100; placeholder={str(placeholder).lower()}"
        ),
        kind="detector",
    )


def _normalize_access(value: str, repository_id: Optional[str] = None) -> Optional[str]:
    normalized = _WS.sub(" ", value.strip().lower())
    if repository_id == _OPEN_MAPPING_SCOPE_REPOSITORY:
        exact_source = _normalize_exact_mapping_source(value)
        normalized = _open_mapping_access_aliases().get(exact_source, normalized)
    normalized = _ACCESS_ALIASES.get(normalized, normalized)
    return normalized if normalized in _ACCESS_STATES else None


def _access_declared(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del signal_id
    field = "access_right"
    if _missing(record, field):
        return _source_missing(field, "access.declared.v1")
    access = _normalize_access(record[field], repository_id)
    if access is None:
        return _decision(
            "not_evaluable",
            locator=field,
            note="access.declared.v1: explicit value is outside the frozen access vocabulary",
        )
    return _decision(
        "present",
        locator=field,
        note=f"access.declared.v1: normalized access state is {access}",
    )


def _resolve_license(
    value: str, repository_id: Optional[str] = None
) -> Optional[tuple[str, str]]:
    exact_source = _normalize_exact_mapping_source(value)
    if repository_id == _OPEN_MAPPING_SCOPE_REPOSITORY:
        if exact_source in _open_mapping_excluded_license_values():
            return None
        exact_mapping = _open_mapping_license_aliases().get(exact_source)
        if exact_mapping is not None:
            return exact_mapping

    normalized = _WS.sub(" ", value.strip().lower()).rstrip("/")
    match = _CREATIVE_COMMONS_URL.search(normalized)
    if match:
        family, version = match.groups()
        if family is None:
            return "cc-zero", "permissive"
        license_id = f"cc-{family}-{version}"
        classification = (
            "permissive" if license_id in _PERMISSIVE_LICENSES else "restrictive"
        )
        return license_id, classification
    normalized = normalized.replace("_", " ")
    if normalized in _LICENSE_ALIASES:
        normalized = _LICENSE_ALIASES[normalized]
    else:
        normalized = normalized.replace(" ", "-")
    if normalized in _PERMISSIVE_LICENSES:
        return normalized, "permissive"
    if normalized in _RESTRICTIVE_LICENSES:
        return normalized, "restrictive"
    return None


def _normalize_license(
    value: str, repository_id: Optional[str] = None
) -> Optional[str]:
    resolution = _resolve_license(value, repository_id)
    return resolution[0] if resolution is not None else None


def _license_declared(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del signal_id
    field = "license_tag"
    if _missing(record, field):
        return _source_missing(field, "license.recognized.v1")
    license_id = _normalize_license(record[field], repository_id)
    if license_id is None:
        return _decision(
            "not_evaluable",
            locator=field,
            note="license.recognized.v1: value is outside the frozen recognized-license vocabulary",
        )
    return _decision(
        "present",
        locator=field,
        note=f"license.recognized.v1: normalized machine-readable license is {license_id}",
    )


def _license_permissive(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del signal_id
    field = "license_tag"
    if _missing(record, field):
        return _source_missing(field, "license.open-data.v1")
    resolution = _resolve_license(record[field], repository_id)
    if resolution is None:
        return _decision(
            "not_evaluable",
            locator=field,
            note="license.open-data.v1: unknown license cannot be classified",
            kind="detector",
        )
    license_id, classification = resolution
    state = "present" if classification == "permissive" else "absent"
    return _decision(
        state,
        locator=field,
        note=f"license.open-data.v1: normalized license is {license_id}",
        kind="detector",
    )


def _embargo_inactive(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del signal_id
    field = "access_right"
    if _missing(record, field):
        return _source_missing(field, "embargo.inactive.v1")
    access = _normalize_access(record[field], repository_id)
    if access is None:
        return _decision(
            "not_evaluable",
            locator=field,
            note="embargo.inactive.v1: access value is outside the frozen vocabulary",
            kind="detector",
        )
    if access not in {"open", "public"}:
        return _decision(
            "absent",
            locator=field,
            note=f"embargo.inactive.v1: normalized access state is {access}",
            kind="detector",
        )
    embargo_field = "embargo_date"
    if embargo_field not in record:
        return _source_missing(embargo_field, "embargo.inactive.v1")
    embargo_date = record[embargo_field]
    if embargo_date is None or not embargo_date.strip():
        return _decision(
            "present",
            locator=f"{field},{embargo_field}",
            note=(
                "embargo.inactive.v1: access is open/public and embargo_date "
                "is explicitly null or blank"
            ),
            kind="detector",
        )
    return _decision(
        "not_evaluable",
        locator=f"{field},{embargo_field}",
        note=(
            "embargo.inactive.v1: non-empty embargo_date cannot be classified "
            "without an evaluation date bound to the adapter identity"
        ),
        kind="policy",
    )


def _positive_boolean(
    record: Mapping[str, Any], field: str, rule_id: str
) -> dict[str, Any]:
    if field not in record:
        return _source_missing(field, rule_id)
    if record[field] is True:
        return _decision(
            "present",
            locator=field,
            note=f"{rule_id}: source-specific normalized flag is true",
        )
    return _decision(
        "not_evaluable",
        locator=field,
        note=f"{rule_id}: false is an importer default and does not prove absence",
        kind="policy",
    )


def _funding_positive(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del repository_id, signal_id
    return _positive_boolean(record, "funder_id", "funding.present.v1")


def _geo_controlled_subject(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del repository_id, signal_id
    field = "keywords"
    if _missing(record, field):
        return _source_missing(field, "geo.subject-type.v1")
    keywords = [item.strip() for item in record[field]]
    if len(keywords) < 2 or not keywords[1]:
        return _decision(
            "not_evaluable",
            locator=f"{field}[1]",
            note="geo.subject-type.v1: ordered source-Type slot is absent",
            kind="policy",
        )
    source_type = keywords[1].casefold()
    matched = next(
        (
            subject
            for subject in _GEO_CONTROLLED_SUBJECTS
            if source_type.startswith(subject)
        ),
        None,
    )
    return _decision(
        "present" if matched else "absent",
        locator=field,
        note=(
            f"geo.subject-type.v1: ordered source-Type slot matched {matched}"
            if matched
            else "geo.subject-type.v1: explicit source-Type slot has no recognized GEO profiling family"
        ),
        kind="detector",
    )


def _geo_overall_design(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del repository_id, signal_id
    field = "description"
    if _missing(record, field):
        return _source_missing(field, "geo.overall-design.v1")
    text = _normalize_text(record[field])
    match = _OVERALL_DESIGN.search(text)
    design_length = len(_normalize_text(match.group(1))) if match else 0
    state = "present" if design_length >= 20 else "absent"
    return _decision(
        state,
        locator=field,
        note=(
            "geo.overall-design.v1: normalized Overall Design section length is "
            f"{design_length}; threshold is 20"
        ),
        kind="detector",
    )


def _openneuro_documentation_positive(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del repository_id, signal_id
    return _positive_boolean(record, "has_readme", "readme.present.v1")


def _openneuro_versioned_identifier(
    record: Mapping[str, Any], repository_id: str, signal_id: str
) -> dict[str, Any]:
    del repository_id, signal_id
    field = "doi"
    if _missing(record, field):
        return _source_missing(field, "openneuro.version-doi.v1")
    matched = _OPENNEURO_VERSION.search(record[field]) is not None
    return _decision(
        "present" if matched else "absent",
        locator=field,
        note=(
            "openneuro.version-doi.v1: explicit identifier "
            + ("matches" if matched else "does not match")
            + " the versioned OpenNeuro dataset DOI pattern"
        ),
        kind="detector",
    )


Rule = Callable[[Mapping[str, Any], str, str], dict[str, Any]]
_RULES: dict[str, Rule] = {
    "access.declared.v1": _access_declared,
    "description.substantive.v1": _description_substantive,
    "embargo.inactive.v1": _embargo_inactive,
    "funding.present.v1": _funding_positive,
    "geo.overall-design.v1": _geo_overall_design,
    "geo.subject-type.v1": _geo_controlled_subject,
    "license.open-data.v1": _license_permissive,
    "license.recognized.v1": _license_declared,
    "openneuro.version-doi.v1": _openneuro_versioned_identifier,
    "readme.present.v1": _openneuro_documentation_positive,
}


def _unsupported_decision(repository_id: str, signal_id: str) -> dict[str, Any]:
    return _decision(
        "unsupported",
        locator=f"repository:{repository_id}/signal:{signal_id}",
        note=(
            "repository policy: flattened snapshot does not retain native evidence "
            "that proves this signal"
        ),
        kind="policy",
    )


def _policy_not_evaluable_decision(
    repository_id: str, signal_id: str
) -> dict[str, Any]:
    policy = repository_policy(repository_id)
    return _decision(
        "not_evaluable",
        locator=(
            f"pledge:{PLEDGE_VERSION}/repository:{repository_id}/signal:{signal_id}"
        ),
        note=(
            "frozen pledge mapping: a related normalized field is retained, "
            "but its meaning, granularity, or provenance cannot decide this signal; "
            f"mapping_sha256={policy['pledge_mapping_sha256']}"
        ),
        kind="policy",
    )


def _evaluate_normalized_record(
    record: Mapping[str, Any],
    repository_id: str,
    *,
    include_evidence: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    normalized = validate_normalized_record(record)
    policy = repository_policy(repository_id)
    canonical_repository_id = policy["id"]
    source_repository_id = repository_policy(normalized["repository"])["id"]
    if source_repository_id != canonical_repository_id:
        raise NormalizedRecordError(
            "record.repository does not match the selected run policy: "
            f"{normalized['repository']!r} != {policy['name']!r}"
        )
    supported = policy["supported"]
    policy_not_evaluable = set(policy["not_evaluable"])
    decisions: dict[str, Any] = {}
    for signal_id in _signal_ids():
        rule_id = supported.get(signal_id)
        if rule_id is None:
            if signal_id in policy_not_evaluable:
                decisions[signal_id] = (
                    _policy_not_evaluable_decision(canonical_repository_id, signal_id)
                    if include_evidence
                    else "not_evaluable"
                )
            else:
                decisions[signal_id] = (
                    _unsupported_decision(canonical_repository_id, signal_id)
                    if include_evidence
                    else "unsupported"
                )
            continue
        rule = _RULES.get(rule_id)
        if rule is None:
            raise NormalizedProductionContractError(
                f"policy references unimplemented rule {rule_id}"
            )
        decision = rule(normalized, canonical_repository_id, signal_id)
        decisions[signal_id] = decision if include_evidence else decision["state"]

    reported_unscored = {
        "views": normalized.get("views"),
        "downloads": normalized.get("download_count"),
        "citations": normalized.get("citation_count"),
        "derivatives": None,
        "mentions": None,
    }
    return normalized, policy, decisions, reported_unscored


def adapt_normalized_record(
    record: Mapping[str, Any], repository_id: str
) -> dict[str, Any]:
    """Adapt and score one validated normalized production record.

    The returned object is the canonical SHARE 2.0 score-result contract, with
    evidence receipts for all 25 terminal decisions.
    """

    normalized, policy, decisions, reported_unscored = _evaluate_normalized_record(
        record, repository_id, include_evidence=True
    )
    try:
        return build_canonical_result(
            {
                "record_id": normalized["id"],
                "repository_id": policy["id"],
                "signals": decisions,
                "reported_unscored": reported_unscored,
            },
            manifest=_canonical_manifest(),
            producer_name="share-implementation",
            producer_version=IMPLEMENTATION_VERSION,
        )
    except ScoreResultContractError as exc:
        raise NormalizedProductionContractError(
            f"adapter produced a non-canonical score result: {exc}"
        ) from exc


def _result_sha256(result: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(result)).hexdigest()


def _masks_from_states(states: Mapping[str, str]) -> dict[str, int]:
    masks = {
        "supported_mask": 0,
        "evaluable_mask": 0,
        "passed_mask": 0,
        "source_missing_mask": 0,
        "failed_mask": 0,
    }
    if tuple(states) != _signal_ids():
        raise NormalizedProductionContractError(
            "terminal states moved from signal order"
        )
    for bit, signal_id in enumerate(_signal_ids()):
        state = states[signal_id]
        flag = 1 << bit
        if state != "unsupported":
            masks["supported_mask"] |= flag
        if state in {"present", "absent"}:
            masks["evaluable_mask"] |= flag
        if state == "present":
            masks["passed_mask"] |= flag
        if state == "source_missing":
            masks["source_missing_mask"] |= flag
        if state == "failed":
            masks["failed_mask"] |= flag

    supported = masks["supported_mask"]
    evaluable = masks["evaluable_mask"]
    passed = masks["passed_mask"]
    source_missing = masks["source_missing_mask"]
    failed = masks["failed_mask"]
    valid = (
        all(0 <= value <= ALL_SIGNAL_MASK for value in masks.values())
        and evaluable & ~supported == 0
        and passed & ~evaluable == 0
        and source_missing & ~supported == 0
        and failed & ~supported == 0
        and source_missing & evaluable == 0
        and source_missing & failed == 0
        and failed & evaluable == 0
    )
    if not valid:
        raise NormalizedProductionContractError("terminal-state masks are inconsistent")
    return masks


def signal_masks(result: Mapping[str, Any]) -> dict[str, int]:
    """Encode canonical signal states using the backend's fixed bit order."""

    signals = result.get("signals")
    if not isinstance(signals, list) or len(signals) != 25:
        raise NormalizedProductionContractError(
            "canonical result must contain 25 signals before mask encoding"
        )
    states: dict[str, str] = {}
    for signal, expected_id in zip(signals, _signal_ids()):
        if signal.get("id") != expected_id:
            raise NormalizedProductionContractError(
                "canonical signal order moved before mask encoding"
            )
        states[expected_id] = signal.get("state")
    return _masks_from_states(states)


def terminal_status_code(masks: Mapping[str, int]) -> int:
    """Return the backend terminal record status for one mask set."""

    if masks["failed_mask"]:
        return STATUS_CODES["failed"]
    if not masks["supported_mask"]:
        return STATUS_CODES["unsupported"]
    if not masks["evaluable_mask"]:
        return STATUS_CODES["not_evaluable"]
    return STATUS_CODES["scored"]


def compact_score_row(result: Mapping[str, Any]) -> dict[str, Any]:
    """Project a canonical result into the backend's compact score payload."""

    record = result["record"]
    repository_id = record["repository_id"]
    policy = repository_policy(repository_id)
    identity = adapter_identity()
    per_bucket = result["scoring"]["per_bucket"]
    masks = signal_masks(result)
    return {
        "record_id": record["id"],
        "source_record_key": record["id"],
        "repository_id": repository_id,
        "rubric_version": result["rubric"]["version"],
        "adapter_sha256": identity["sha256"],
        "canonical_result_sha256": _result_sha256(result),
        "status": terminal_status_code(masks),
        "share_score": result["scoring"]["share_score"],
        "support_ceiling": policy["support_ceiling"],
        "stewardship_score": per_bucket["S"]["score"],
        "harmonization_score": per_bucket["H"]["score"],
        "access_score": per_bucket["A"]["score"],
        "reusability_score": per_bucket["R"]["score"],
        "engagement_score": per_bucket["E"]["score"],
        **masks,
        "reported_unscored": result["reported_unscored"],
    }


def score_normalized_record_compact(
    record: Mapping[str, Any], repository_id: str
) -> dict[str, Any]:
    """Score one row directly into the compact backend payload.

    This avoids materializing and validating the large canonical evidence
    envelope on full-corpus runs. Terminal states use the same detector rules;
    bounded canaries still call :func:`adapt_normalized_record` for receipts.
    """

    normalized, policy, states, outcomes = _evaluate_normalized_record(
        record, repository_id, include_evidence=False
    )
    masks = _masks_from_states(states)
    bucket_scores = {bucket_id: 0 for bucket_id in "SHARE"}
    for signal_id, state in states.items():
        if state == "present":
            bucket_scores[signal_id[0]] += 4
    share_score = sum(bucket_scores.values())
    if share_score > policy["support_ceiling"]:
        raise NormalizedProductionContractError(
            "score exceeds repository support ceiling"
        )
    return {
        "record_id": normalized["id"],
        "source_record_key": normalized["id"],
        "repository_id": policy["id"],
        "rubric_version": EXPECTED_RUBRIC_VERSION,
        "adapter_sha256": adapter_identity()["sha256"],
        "canonical_result_sha256": None,
        "status": terminal_status_code(masks),
        "share_score": float(share_score),
        "support_ceiling": policy["support_ceiling"],
        "stewardship_score": float(bucket_scores["S"]),
        "harmonization_score": float(bucket_scores["H"]),
        "access_score": float(bucket_scores["A"]),
        "reusability_score": float(bucket_scores["R"]),
        "engagement_score": float(bucket_scores["E"]),
        **masks,
        "reported_unscored": outcomes,
    }


def score_normalized_record(
    record: Mapping[str, Any], repository_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return both the canonical evidence result and compact bulk-load row."""

    result = adapt_normalized_record(record, repository_id)
    compact = compact_score_row(result)
    if result["scoring"]["share_score"] > compact["support_ceiling"]:
        raise NormalizedProductionContractError(
            "score exceeds repository support ceiling"
        )
    return result, compact


def support_ceiling(repository_id: str) -> int:
    """Return the fixed-denominator maximum score supported after flattening."""

    return int(repository_policy(repository_id)["support_ceiling"])


def supported_signals(repository_id: str) -> tuple[str, ...]:
    """Return executable supported signal IDs in rubric order."""

    supported = set(repository_policy(repository_id)["supported"])
    return tuple(signal_id for signal_id in _signal_ids() if signal_id in supported)


def not_evaluable_signals(repository_id: str) -> tuple[str, ...]:
    """Return pledge-level policy-not-evaluable signal IDs in rubric order."""

    not_evaluable = set(repository_policy(repository_id)["not_evaluable"])
    return tuple(signal_id for signal_id in _signal_ids() if signal_id in not_evaluable)


def canonical_json_line(value: Mapping[str, Any]) -> bytes:
    """Serialize a deterministic compact JSON Lines unit."""

    return _canonical_bytes(value) + b"\n"


__all__: Sequence[str] = (
    "ADAPTER_NAME",
    "ADAPTER_VERSION",
    "OPEN_MAPPING_REGISTRY_PATH",
    "OPEN_MAPPING_REGISTRY_SHA256",
    "POLICY_SHA256",
    "PLEDGE_MAPPING_RECEIPT_SHA256",
    "PLEDGE_VERSION",
    "REPOSITORY_IDS",
    "RECORD_SCORES_FORMAT",
    "SOURCE_SCHEMA_SHA256",
    "SOURCE_AUDIT_PATH",
    "SOURCE_AUDIT_SHA256",
    "SOURCE_STREAM_FORMAT",
    "SOURCE_STREAM_TRANSPORT",
    "NormalizedProductionContractError",
    "NormalizedRecordError",
    "adapt_normalized_record",
    "adapter_identity",
    "canonical_json_line",
    "compact_score_row",
    "load_policy_manifest",
    "load_open_mapping_registry",
    "load_source_audit",
    "load_pledge_mapping_receipt",
    "load_source_schema",
    "repository_policy",
    "score_normalized_record",
    "score_normalized_record_compact",
    "signal_masks",
    "support_ceiling",
    "not_evaluable_signals",
    "supported_signals",
    "terminal_status_code",
    "validate_normalized_record",
)
