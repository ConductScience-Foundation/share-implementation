import csv
import hashlib
import json
from pathlib import Path

import pytest

import scoring.score_production_snapshot as batch_module
from scoring.score_production_snapshot import (
    CSV_FIELDS,
    RANGE_SHARD_ALGORITHM,
    BatchRunError,
    build_score_digest,
    run_batch,
)
from scoring.shard_production_snapshot import SHARD_ALGORITHM, shard_index_for_id


DIGEST = "a" * 64
FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "normalized_production_cases.json").read_text(
        encoding="utf-8"
    )
)


def _write_jsonl(path, records):
    path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
        newline="",
    )


def _kwargs(tmp_path, input_path, *, expected_count, suffix="one"):
    return {
        "input_path": input_path,
        "output_path": tmp_path / f"scores-{suffix}.csv",
        "manifest_path": tmp_path / f"scores-{suffix}.manifest.json",
        "repository_id": "zenodo",
        "score_run_id": "run-0001",
        "shard_index": 0,
        "shard_count": 1,
        "partition_algorithm": RANGE_SHARD_ALGORITHM,
        "expected_count": expected_count,
        "source_snapshot_ref": "azure-restored-records-2026-07-14",
        "source_manifest_uri": "source-manifest.json",
        "source_manifest_sha256": DIGEST,
        "eligibility_manifest_uri": "eligibility-manifest.json",
        "eligibility_manifest_sha256": DIGEST,
        "pledge_uri": "pledges/zenodo.json",
        "pledge_version": "2.0.0-beta.1",
        "pledge_sha256": DIGEST,
        "input_format": "jsonl",
        "checkpoint_every": 1,
    }


def test_scorer_identity_is_bound_to_the_frozen_adapter_transport():
    assert batch_module.scorer_identity()["sha256"] == (
        "2b17c2b3e4c7f3fcbe15ce177a8eeabbf7eb1aa22e02f588fbf47210fe7f3cd4"
    )


def _rows(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_jsonl_batch_emits_exact_csv_contract_and_reconciled_manifest(tmp_path):
    records = []
    for index, fixture_name in enumerate(("negative", "missing", "positive"), start=1):
        record = dict(FIXTURES["zenodo"][fixture_name])
        record["id"] = f"record-{index:03d}"
        records.append(record)
    input_path = tmp_path / "psql-row-to-json-text.jsonl"
    _write_jsonl(input_path, records)
    kwargs = _kwargs(tmp_path, input_path, expected_count=3)

    manifest = run_batch(**kwargs)

    output = kwargs["output_path"]
    payload = output.read_bytes()
    assert b"\r\n" not in payload
    assert payload.splitlines()[0].decode("utf-8").split(",") == list(CSV_FIELDS)
    rows = _rows(output)
    assert [row["record_id"] for row in rows] == [record["id"] for record in records]
    assert all(row["source_record_key"] == row["record_id"] for row in rows)
    assert all(row["score_run_id"] == "run-0001" for row in rows)
    assert [row["status"] for row in rows] == ["1", "3", "1"]
    assert int(rows[1]["source_missing_mask"]).bit_count() == 6
    assert int(rows[1]["supported_mask"]).bit_count() == 11
    assert manifest["artifact"]["format"] == "record-scores-csv-v1"
    assert manifest["artifact"]["header"] == list(CSV_FIELDS)
    assert manifest["artifact"]["row_count"] == 3
    assert manifest["artifact"]["byte_count"] == len(payload)
    assert manifest["artifact"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert manifest["counts"]["terminal_rows"] == 3
    assert manifest["counts"]["unkeyed_dead_letter_rows"] == 0
    assert manifest["reconciliation"]["valid"] is True
    assert not kwargs["output_path"].with_suffix(".csv.checkpoint.json").exists()


def test_artifact_bytes_are_deterministic_for_same_run_and_input(tmp_path):
    records = []
    for index in range(4):
        record = dict(FIXTURES["zenodo"]["positive"])
        record["id"] = f"deterministic-{index:03d}"
        records.append(record)
    input_path = tmp_path / "input.jsonl"
    _write_jsonl(input_path, records)
    first = _kwargs(tmp_path, input_path, expected_count=4, suffix="first")
    second = _kwargs(tmp_path, input_path, expected_count=4, suffix="second")
    run_batch(**first)
    run_batch(**second)
    assert first["output_path"].read_bytes() == second["output_path"].read_bytes()


def test_wrapped_records_transport_is_streamed_without_loading_array(tmp_path):
    records = []
    for index in range(2):
        record = dict(FIXTURES["zenodo"]["positive"])
        record["id"] = f"wrapped-{index:03d}"
        records.append(record)
    input_path = tmp_path / "records.json"
    input_path.write_text(
        json.dumps({"records": records}, ensure_ascii=False), encoding="utf-8"
    )
    kwargs = _kwargs(tmp_path, input_path, expected_count=2, suffix="wrapped")
    kwargs["input_format"] = "records-json"
    manifest = run_batch(**kwargs)
    assert manifest["input"]["format"] == "records-json"
    assert len(_rows(kwargs["output_path"])) == 2


def test_keyed_malformed_record_becomes_terminal_failed_row_and_dead_letter(tmp_path):
    record = {
        "id": "failed-001",
        "repository": "zenodo",
        "access_right": ["not", "flat"],
    }
    input_path = tmp_path / "malformed.jsonl"
    _write_jsonl(input_path, [record])
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="failed")
    manifest = run_batch(**kwargs)
    row = _rows(kwargs["output_path"])[0]
    assert row["status"] == "4"
    assert row["total_score"] == ""
    assert row["error_code"] == "normalized_record_invalid"
    assert row["error_ref"].endswith("#ordinal=0")
    assert int(row["failed_mask"]).bit_count() == 6
    assert int(row["supported_mask"]).bit_count() == 11
    assert int(row["failed_mask"]) & ~int(row["supported_mask"]) == 0
    assert manifest["counts"]["failed"] == 1
    assert manifest["counts"]["dead_letter_rows"] == 1
    assert manifest["counts"]["unkeyed_dead_letter_rows"] == 0


def test_failed_all_unsupported_record_keeps_zero_signal_masks(tmp_path):
    record = {
        "id": "figshare-failed-001",
        "repository": "Figshare",
        "access_right": ["not", "flat"],
    }
    input_path = tmp_path / "figshare-malformed.jsonl"
    _write_jsonl(input_path, [record])
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="figshare-failed")
    kwargs.update(
        {
            "repository_id": "figshare",
            "pledge_uri": "pledges/figshare.json",
        }
    )
    manifest = run_batch(**kwargs)
    row = _rows(kwargs["output_path"])[0]
    assert row["status"] == "4"
    assert row["error_code"] == "normalized_record_invalid"
    assert row["supported_mask"] == "0"
    assert row["failed_mask"] == "0"
    assert manifest["counts"]["failed"] == 1


def test_unkeyed_malformed_json_blocks_complete_shard_publication(tmp_path):
    input_path = tmp_path / "unkeyed.jsonl"
    input_path.write_bytes(b"{not-json}\n")
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="unkeyed")
    with pytest.raises(BatchRunError, match="lacks usable id/repository"):
        run_batch(**kwargs)
    assert not kwargs["output_path"].exists()
    assert not kwargs["manifest_path"].exists()


def test_input_must_be_strictly_sorted_and_unique(tmp_path):
    records = []
    for record_id in ("z-last", "a-first"):
        record = dict(FIXTURES["zenodo"]["positive"])
        record["id"] = record_id
        records.append(record)
    input_path = tmp_path / "unsorted.jsonl"
    _write_jsonl(input_path, records)
    kwargs = _kwargs(tmp_path, input_path, expected_count=2, suffix="unsorted")
    with pytest.raises(BatchRunError, match="strictly sorted"):
        run_batch(**kwargs)
    assert not kwargs["output_path"].exists()


def test_checkpoint_resume_truncates_to_last_durable_offsets(tmp_path, monkeypatch):
    records = []
    for index in range(3):
        record = dict(FIXTURES["zenodo"]["positive"])
        record["id"] = f"resume-{index:03d}"
        records.append(record)
    input_path = tmp_path / "resume.jsonl"
    _write_jsonl(input_path, records)
    kwargs = _kwargs(tmp_path, input_path, expected_count=3, suffix="resume")
    original = batch_module.score_normalized_record_compact
    calls = {"count": 0}

    def interrupt_after_first(record, repository_id):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("simulated interruption")
        return original(record, repository_id)

    monkeypatch.setattr(
        batch_module, "score_normalized_record_compact", interrupt_after_first
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_batch(**kwargs)
    checkpoint = kwargs["output_path"].with_suffix(".csv.checkpoint.json")
    assert checkpoint.exists()

    monkeypatch.setattr(batch_module, "score_normalized_record_compact", original)
    manifest = run_batch(**{**kwargs, "resume": True})
    assert manifest["counts"]["terminal_rows"] == 3
    assert len(_rows(kwargs["output_path"])) == 3
    assert not checkpoint.exists()


def test_canonical_evidence_output_is_explicit_and_bounded(tmp_path):
    records = []
    for index in range(3):
        record = dict(FIXTURES["zenodo"]["positive"])
        record["id"] = f"evidence-{index:03d}"
        records.append(record)
    input_path = tmp_path / "evidence.jsonl"
    _write_jsonl(input_path, records)
    kwargs = _kwargs(tmp_path, input_path, expected_count=3, suffix="evidence")
    evidence = tmp_path / "evidence.canary.jsonl"
    manifest = run_batch(
        **kwargs,
        evidence_path=evidence,
        evidence_limit=1,
    )
    evidence_lines = evidence.read_bytes().splitlines()
    rows = _rows(kwargs["output_path"])
    assert len(evidence_lines) == 1
    assert rows[0]["evidence_ref"] == "evidence.canary.jsonl#line=1"
    assert rows[0]["evidence_sha256"] == hashlib.sha256(evidence_lines[0]).hexdigest()
    assert rows[1]["evidence_ref"] == ""
    assert manifest["evidence"]["row_count"] == 1
    assert manifest["evidence"]["bounded_limit"] == 1


def test_score_digest_matches_frozen_backend_preimage():
    digest = build_score_digest(
        score_run_id="run-vector",
        shard_index=7,
        record_id="rec-α",
        source_record_key="rec-α",
        status="scored",
        total_score=12,
        bucket_scores={"S": 4, "H": 0, "A": 8, "R": 0, "E": 0},
        supported_mask=15,
        evaluable_mask=13,
        passed_mask=13,
        source_missing_mask=2,
        failed_mask=0,
        evidence_sha256=None,
        error_code=None,
    )
    assert digest == "72580e386d68bdc034f5ef9085fc363dcfc643e3ddb5cbadcf1c70603b44c3d5"


def test_hash_partition_membership_is_verified_and_recorded(tmp_path):
    record = dict(FIXTURES["zenodo"]["positive"])
    record["id"] = "record-001"
    shard_count = 4
    shard_index = shard_index_for_id(record["id"], shard_count)
    input_path = tmp_path / "hash-shard.jsonl"
    _write_jsonl(input_path, [record])
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="hash-shard")
    kwargs.update(
        {
            "shard_count": shard_count,
            "shard_index": shard_index,
            "partition_algorithm": SHARD_ALGORITHM,
        }
    )

    manifest = run_batch(**kwargs)

    assert manifest["score_run"]["partition_algorithm"] == SHARD_ALGORITHM
    assert manifest["score_run"]["shard_key"] == (
        f"{SHARD_ALGORITHM}:{shard_count}:{shard_index}"
    )


def test_record_outside_declared_hash_shard_blocks_publication(tmp_path):
    record = dict(FIXTURES["zenodo"]["positive"])
    record["id"] = "record-001"
    input_path = tmp_path / "wrong-hash-shard.jsonl"
    _write_jsonl(input_path, [record])
    actual_index = shard_index_for_id(record["id"], 4)
    wrong_index = (actual_index + 1) % 4
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="wrong-hash")
    kwargs.update(
        {
            "shard_count": 4,
            "shard_index": wrong_index,
            "partition_algorithm": SHARD_ALGORITHM,
        }
    )

    with pytest.raises(BatchRunError, match="does not belong to hash shard"):
        run_batch(**kwargs)
    assert not kwargs["output_path"].exists()
    assert not kwargs["manifest_path"].exists()


def test_pledge_version_must_be_semver(tmp_path):
    record = dict(FIXTURES["zenodo"]["positive"])
    input_path = tmp_path / "bad-pledge-version.jsonl"
    _write_jsonl(input_path, [record])
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="bad-semver")
    kwargs["pledge_version"] = "version-two"
    with pytest.raises(BatchRunError, match="semantic versioning"):
        run_batch(**kwargs)


def test_range_partition_identity_is_explicit(tmp_path):
    record = dict(FIXTURES["zenodo"]["positive"])
    input_path = tmp_path / "range-shard.jsonl"
    _write_jsonl(input_path, [record])
    kwargs = _kwargs(tmp_path, input_path, expected_count=1, suffix="range")
    manifest = run_batch(**kwargs)
    assert manifest["score_run"]["partition_algorithm"] == RANGE_SHARD_ALGORITHM
