"""Score a frozen CCDI Data Catalog snapshot as a named SHARE collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, OrderedDict
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from .interpretability import build_evidence_bundle
from .tier1_score import SIGNAL_IDS, score_row
from .tier1_score_compat import CompatibilityProfile, compatibility_decisions


SOURCE_URL = "https://datacatalog.ccdi.cancer.gov/service/datasets/search"
RESOURCE_URL = "https://datacatalog.ccdi.cancer.gov/service/dataresources/all"
DETAIL_URL = "https://datacatalog.ccdi.cancer.gov/service/datasets/{}"
REQUEST_BODY = {"pageInfo": {"page": 1, "pageSize": 500}}
PROFILE_ID = "ccdi-data-catalog-public-metadata-v1"
PROFILE_VERSION = "1.0.0"
RECORD_CONTRACT = "ccdi-catalog-record/1.0.0"
SUPPORTED_SIGNALS = frozenset({"S4", "H1", "H5", "E1", "E3"})
PLACEHOLDERS = frozenset({"", "n/a", "not applicable", "not reported", "unknown"})


class CatalogContractError(ValueError):
    """The source snapshot cannot produce a complete collection release."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_json(path: Path) -> tuple[Any, bytes]:
    payload = path.read_bytes()
    try:
        return json.loads(payload.decode("utf-8")), payload
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogContractError(f"invalid JSON at {path}: {exc}") from exc


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )


def _nonblank(value: Any) -> bool:
    return isinstance(value, str) and value.strip().casefold() not in PLACEHOLDERS


def _terms(value: Any) -> list[str]:
    rows = value if isinstance(value, list) else []
    terms: list[str] = []
    for row in rows:
        candidate = row.get("n") or row.get("k") if isinstance(row, Mapping) else row
        if _nonblank(candidate):
            terms.append(candidate.strip())
    return sorted(set(terms), key=str.casefold)


def _attributes(record: Mapping[str, Any]) -> dict[str, list[str]]:
    attributes: dict[str, list[str]] = {}
    additional = record.get("additional")
    if not isinstance(additional, list):
        return attributes
    for item in additional:
        if not isinstance(item, Mapping) or not _nonblank(item.get("attr_name")):
            continue
        values = []
        for entry in item.get("attr_set") or []:
            candidate = entry.get("k") if isinstance(entry, Mapping) else entry
            if _nonblank(candidate):
                values.append(candidate.strip())
        if values:
            attributes[item["attr_name"].strip()] = sorted(set(values), key=str.casefold)
    return attributes


def _funding(attributes: Mapping[str, list[str]]) -> list[str]:
    values: list[str] = []
    for name in ("Grant ID", "Grant Name", "Grant"):
        values.extend(attributes.get(name, ()))
    return sorted(set(values), key=str.casefold)


def _catalog_rows(document: Any) -> list[dict[str, Any]]:
    if not isinstance(document, Mapping) or document.get("status") != "success":
        raise CatalogContractError("catalog response status is not success")
    data = document.get("data")
    if not isinstance(data, Mapping):
        raise CatalogContractError("catalog response has no data object")
    result = data.get("result")
    page = data.get("pageInfo")
    if not isinstance(result, list) or not isinstance(page, Mapping):
        raise CatalogContractError("catalog response has no result or pageInfo")
    total = page.get("total")
    if not isinstance(total, int) or total != len(result):
        raise CatalogContractError(
            f"catalog total {total!r} does not match returned rows {len(result)}"
        )
    rows: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    for ordinal, wrapper in enumerate(result):
        content = wrapper.get("content") if isinstance(wrapper, Mapping) else None
        if not isinstance(content, Mapping):
            raise CatalogContractError(f"catalog row {ordinal} has no content object")
        dataset_id = content.get("dataset_id")
        if not _nonblank(dataset_id):
            raise CatalogContractError(f"catalog row {ordinal} has no dataset_id")
        dataset_id = dataset_id.strip()
        if dataset_id in identifiers:
            raise CatalogContractError(f"duplicate dataset_id {dataset_id!r}")
        identifiers.add(dataset_id)
        rows.append(dict(content))
    return sorted(rows, key=lambda row: row["dataset_id"].encode("utf-8"))


def _resource_count(document: Any) -> int:
    if not isinstance(document, Mapping) or document.get("status") != "success":
        raise CatalogContractError("data-resource response status is not success")
    rows = document.get("data")
    if not isinstance(rows, list):
        raise CatalogContractError("data-resource response has no data array")
    identifiers = {
        row.get("data_resource_id")
        for row in rows
        if isinstance(row, Mapping) and _nonblank(row.get("data_resource_id"))
    }
    if len(identifiers) != len(rows):
        raise CatalogContractError("data-resource identifiers are blank or duplicated")
    return len(rows)


def _profile(source_uri: str, observed_at: str) -> CompatibilityProfile:
    return CompatibilityProfile(
        repository_id="ccdi-data-catalog",
        id_col="dataset_id",
        supported_signals=SUPPORTED_SIGNALS,
        complete_signals=SUPPORTED_SIGNALS,
        columns=(
            "dataset_id",
            "subjects",
            "methods",
            "methods_present",
            "description",
            "related_publication",
            "funding",
        ),
        field_map={
            "S4": ("subjects",),
            "H1": ("methods_present",),
            "H5": ("description",),
            "E1": ("related_publication",),
            "E3": ("funding",),
        },
        source_uri=source_uri,
        observed_at=observed_at,
        form_map={
            "S4": {"subjects": "S4.subject"},
            "H1": {"methods_present": "H1.methodology-field"},
            "H5": {"description": "H5.substantive-description"},
            "E1": {"related_publication": "E1.publication-relation"},
            "E3": {"funding": "E3.funding-statement"},
        },
        binary_signals=frozenset({"H1"}),
        policy_sha256=profile_sha256(),
    )


def profile_document() -> dict[str, Any]:
    return {
        "profile_id": PROFILE_ID,
        "profile_version": PROFILE_VERSION,
        "rubric_version": "2.0.0-beta.2",
        "fixed_denominator": 25,
        "points_per_present_signal": 4,
        "supported_signals": sorted(SUPPORTED_SIGNALS),
        "source": {"url": SOURCE_URL, "request_body": REQUEST_BODY},
        "fields": {
            "S4": ["case_disease_diagnosis", "case_tumor_site"],
            "H1": ["sample_assay_method"],
            "H5": ["desc"],
            "E1": ["published_in"],
            "E3": ["additional.Grant ID", "additional.Grant Name", "additional.Grant"],
        },
    }


def profile_sha256() -> str:
    return _sha256(_canonical_bytes(profile_document()))


def _normalized_record(record: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    attributes = _attributes(record)
    subjects = _terms(record.get("case_disease_diagnosis")) + _terms(
        record.get("case_tumor_site")
    )
    methods = _terms(record.get("sample_assay_method"))
    return (
        {
            "dataset_id": record["dataset_id"],
            "subjects": sorted(set(subjects), key=str.casefold),
            "methods": methods,
            "methods_present": bool(methods),
            "description": record.get("desc"),
            "related_publication": record.get("published_in"),
            "funding": _funding(attributes),
        },
        attributes,
    )


def _recommendation(states: Mapping[str, str]) -> str:
    recommendations = (
        ("E1", "Add the related publication URL or DOI."),
        ("E3", "Add the grant identifier and funder name."),
        ("S4", "Add disease or tumor-site terms."),
        ("H1", "Add the assay or measurement method."),
        ("H5", "Expand the description with cohort, measurements, and reuse context."),
    )
    for signal_id, message in recommendations:
        if states[signal_id] != "present":
            return message
    return (
        "Expose one more reuse surface: access conditions, data-use terms, license, "
        "file inventory, data dictionary, or version history."
    )


def score_catalog_record(
    record: Mapping[str, Any], *, release_version: str, retrieved_at: str
) -> dict[str, Any]:
    dataset_id = record["dataset_id"]
    detail_url = DETAIL_URL.format(quote(dataset_id, safe=""))
    normalized, attributes = _normalized_record(record)
    decisions = compatibility_decisions(normalized, _profile(detail_url, retrieved_at))
    states = OrderedDict((signal_id, decisions[signal_id].state) for signal_id in SIGNAL_IDS)
    evidence, _, evidence_sha256 = build_evidence_bundle(dataset_id, decisions)
    signals = {
        signal_id: {
            "state": decisions[signal_id].state,
            "evidence": evidence["signals"].get(signal_id, {}).get("evidence", []),
        }
        for signal_id in SIGNAL_IDS
    }
    score = score_row(
        states,
        record_id=dataset_id,
        source_record_key=dataset_id,
        score_run_id=f"ccdi-catalog-{release_version}",
        shard_index=0,
        evidence_ref=f"records.jsonl#{dataset_id}",
        evidence_sha256=evidence_sha256,
    )
    return {
        "contract": RECORD_CONTRACT,
        "collection_release": release_version,
        "dataset_id": dataset_id,
        "source_url": detail_url,
        "data_resource_id": record.get("data_resource_id"),
        "data_resource_name": record.get("data_resource_name"),
        "dataset_name": record.get("dataset_name"),
        "description": record.get("desc"),
        "primary_dataset_scope": record.get("primary_dataset_scope"),
        "point_of_contact": record.get("poc"),
        "point_of_contact_email": record.get("poc_email"),
        "published_in": record.get("published_in"),
        "digest_date": record.get("digest_date"),
        "case_count": record.get("case_id"),
        "sample_count": record.get("sample_id"),
        "subjects": normalized["subjects"],
        "methods": normalized["methods"],
        "funding": normalized["funding"],
        "attributes": attributes,
        "score": {
            "total": score["total_score"],
            "ceiling": len(SUPPORTED_SIGNALS) * 4,
            "supported_checks": len(SUPPORTED_SIGNALS),
            "present_checks": sum(state == "present" for state in states.values()),
            "buckets": {
                "S": score["stewardship_score"],
                "H": score["harmonization_score"],
                "A": score["access_score"],
                "R": score["reusability_score"],
                "E": score["engagement_score"],
            },
            "supported_mask": score["supported_mask"],
            "evaluable_mask": score["evaluable_mask"],
            "passed_mask": score["passed_mask"],
            "source_missing_mask": score["source_missing_mask"],
            "failed_mask": score["failed_mask"],
            "score_digest": score["score_digest"],
        },
        "signals": signals,
        "evidence_sha256": evidence_sha256,
        "recommendation": _recommendation(states),
        "source_metadata_sha256": _sha256(_canonical_bytes(record)),
    }


def build_release(
    *,
    catalog_path: Path,
    resources_path: Path,
    output_dir: Path,
    release_version: str,
    retrieved_at: str,
) -> dict[str, Any]:
    catalog, catalog_bytes = _read_json(catalog_path)
    resources, resource_bytes = _read_json(resources_path)
    rows = _catalog_rows(catalog)
    resource_count = _resource_count(resources)
    if len(rows) != 450:
        raise CatalogContractError(
            f"release {release_version} expects 450 catalog rows, found {len(rows)}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    scored = [
        score_catalog_record(row, release_version=release_version, retrieved_at=retrieved_at)
        for row in rows
    ]
    records_path = output_dir / "records.jsonl"
    with records_path.open("wb") as stream:
        for record in scored:
            stream.write(_canonical_bytes(record) + b"\n")

    distribution = Counter(record["score"]["total"] for record in scored)
    signal_passes = {
        signal_id: sum(record["signals"][signal_id]["state"] == "present" for record in scored)
        for signal_id in sorted(SUPPORTED_SIGNALS)
    }
    scores = [record["score"]["total"] for record in scored]
    summary = {
        "contract": "ccdi-catalog-collection/1.0.0",
        "collection_id": "ccdi-catalog",
        "release_version": release_version,
        "rubric_version": "2.0.0-beta.2",
        "profile": {**profile_document(), "sha256": profile_sha256()},
        "published": False,
        "retrieved_at": retrieved_at,
        "record_count": len(scored),
        "data_resource_count": resource_count,
        "score_ceiling": len(SUPPORTED_SIGNALS) * 4,
        "mean_score": round(statistics.fmean(scores), 3),
        "median_score": statistics.median(scores),
        "score_distribution": {str(key): distribution[key] for key in sorted(distribution)},
        "signal_pass_counts": signal_passes,
        "source": {
            "catalog_url": SOURCE_URL,
            "catalog_request_body": REQUEST_BODY,
            "catalog_sha256": _sha256(catalog_bytes),
            "catalog_byte_count": len(catalog_bytes),
            "resources_url": RESOURCE_URL,
            "resources_sha256": _sha256(resource_bytes),
            "resources_byte_count": len(resource_bytes),
        },
    }
    collection_path = output_dir / "collection.json"
    _write_json(collection_path, summary)
    receipt = {
        "contract": "ccdi-catalog-release-receipt/1.0.0",
        "release_version": release_version,
        "created_at": datetime.now().astimezone().isoformat(),
        "source": summary["source"],
        "profile_sha256": profile_sha256(),
        "record_count": len(scored),
        "artifacts": {
            "records.jsonl": {
                "sha256": _sha256(records_path.read_bytes()),
                "byte_count": records_path.stat().st_size,
            },
            "collection.json": {
                "sha256": _sha256(collection_path.read_bytes()),
                "byte_count": collection_path.stat().st_size,
            },
        },
    }
    _write_json(output_dir / "release-receipt.json", receipt)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--release-version", default="0.1.0")
    parser.add_argument("--retrieved-at", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = build_release(
        catalog_path=args.catalog,
        resources_path=args.resources,
        output_dir=args.output_dir,
        release_version=args.release_version,
        retrieved_at=args.retrieved_at,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
