from __future__ import annotations

import json

import pytest

from scoring.ccdi_catalog import CatalogContractError, build_release


def _catalog(record_count: int = 450):
    records = []
    for index in range(record_count):
        records.append(
            {
                "content": {
                    "dataset_id": f"CCDI-test-{index:03d}",
                    "dataset_name": f"Test dataset {index}",
                    "data_resource_id": "CCDI",
                    "data_resource_name": "CCDI",
                    "desc": "A substantive dataset description " + "with reusable context " * 8,
                    "case_disease_diagnosis": [{"n": "Leukemia"}],
                    "sample_assay_method": [{"n": "RNA sequencing"}],
                    "published_in": "https://doi.org/10.1234/example" if index else None,
                    "additional": [
                        {"attr_name": "Grant ID", "attr_set": [{"k": "U01CA000001"}]}
                    ],
                }
            }
        )
    return {
        "status": "success",
        "data": {"pageInfo": {"page": 1, "pageSize": 500, "total": record_count}, "result": records},
    }


def test_build_release_scores_every_record_and_rejects_partial_source(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    resources_path = tmp_path / "resources.json"
    catalog_path.write_text(json.dumps(_catalog()), encoding="utf-8")
    resources_path.write_text(
        json.dumps({"status": "success", "data": [{"data_resource_id": "CCDI"}]}),
        encoding="utf-8",
    )

    summary = build_release(
        catalog_path=catalog_path,
        resources_path=resources_path,
        output_dir=tmp_path / "release",
        release_version="0.1.0",
        retrieved_at="2026-08-30T12:00:00Z",
    )

    assert summary["record_count"] == 450
    assert summary["score_ceiling"] == 20
    assert summary["score_distribution"] == {"16": 1, "20": 449}
    first = json.loads((tmp_path / "release" / "records.jsonl").read_text().splitlines()[0])
    assert first["dataset_id"] == "CCDI-test-000"
    assert first["score"]["total"] == 16
    assert first["signals"]["E1"]["state"] == "absent"
    assert first["recommendation"] == "Add the related publication URL or DOI."

    catalog_path.write_text(json.dumps(_catalog(449)), encoding="utf-8")
    with pytest.raises(CatalogContractError, match="expects 450"):
        build_release(
            catalog_path=catalog_path,
            resources_path=resources_path,
            output_dir=tmp_path / "partial",
            release_version="0.1.0",
            retrieved_at="2026-08-30T12:00:00Z",
        )
