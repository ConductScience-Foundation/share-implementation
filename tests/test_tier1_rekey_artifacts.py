from __future__ import annotations

import csv
import hashlib
import json

from scoring.normalized_production_snapshot import STATUS_CODES
from scoring.score_production_snapshot import CSV_FIELDS, build_score_digest
from scoring.tier1_rekey_artifacts import rekey_artifact


def _row(record_id: str, status: str, *, evidence_sha256: str = "") -> dict[str, str]:
    status_code = STATUS_CODES[status]
    row = dict(zip(CSV_FIELDS, [""] * len(CSV_FIELDS)))
    row.update(
        {
            "score_run_id": "old-run",
            "record_id": record_id,
            "shard_index": "0",
            "source_record_key": f"native:{record_id}",
            "status": str(status_code),
            "total_score": "4" if status == "scored" else "0",
            "stewardship_score": "4" if status == "scored" else "0",
            "harmonization_score": "0",
            "access_score": "0",
            "reusability_score": "0",
            "engagement_score": "0",
            "supported_mask": "1",
            "evaluable_mask": "1" if status == "scored" else "0",
            "passed_mask": "1" if status == "scored" else "0",
            "source_missing_mask": "0" if status == "scored" else "1",
            "failed_mask": "0",
            "evidence_ref": "evidence.jsonl#row=1" if evidence_sha256 else "",
            "evidence_sha256": evidence_sha256,
        }
    )
    row["score_digest"] = build_score_digest(
        score_run_id=row["score_run_id"], shard_index=0, record_id=record_id,
        source_record_key=row["source_record_key"], status=status,
        total_score=int(row["total_score"]),
        bucket_scores={"S": int(row["stewardship_score"]), "H": 0, "A": 0, "R": 0, "E": 0},
        supported_mask=1, evaluable_mask=int(row["evaluable_mask"]),
        passed_mask=int(row["passed_mask"]), source_missing_mask=int(row["source_missing_mask"]),
        failed_mask=0, evidence_sha256=evidence_sha256 or None, error_code=None,
    )
    return row


def test_rekey_updates_only_run_identity_and_digest(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    csv_path = source / "repo-shard-00000-of-00001.csv"
    evidence_path = source / "evidence.jsonl"
    evidence_path.write_text('{"record_id":"one"}\n', encoding="utf-8")
    rows = [_row("one", "scored", evidence_sha256="a" * 64), _row("two", "not_evaluable")]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "manifest_contract": {"name": "tier1-record-scores-manifest", "version": "2.0.0"},
        "artifact_format": "record-scores-csv-v1", "csv_header": list(CSV_FIELDS),
        "repo": "example", "score_run_id": "old-run",
        "counts": {"input_records": 2, "terminal_rows": 2, "scored": 1, "unsupported": 0, "not_evaluable": 1, "failed": 0},
        "shards": [{"shard_index": 0, "uri": csv_path.name, "byte_count": csv_path.stat().st_size, "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}],
        "evidence": {"sidecars": [{"uri": evidence_path.name}]},
        "dead_letter": {"uri": "dead-letter.jsonl"},
    }
    (source / "dead-letter.jsonl").write_text("", encoding="utf-8")
    (source / "example.record-scores-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    run_id = "123e4567-e89b-42d3-a456-426614174000"
    output = tmp_path / "output"
    updated = rekey_artifact(source, output, run_id)
    with (output / csv_path.name).open(encoding="utf-8", newline="") as stream:
        rewritten = list(csv.DictReader(stream))

    assert updated["score_run_id"] == run_id
    assert [row["score_run_id"] for row in rewritten] == [run_id, run_id]
    assert rewritten[0]["score_digest"] != rows[0]["score_digest"]
    assert rewritten[0]["score_digest"] == build_score_digest(
        score_run_id=run_id, shard_index=0, record_id="one", source_record_key="native:one",
        status="scored", total_score=4, bucket_scores={"S": 4, "H": 0, "A": 0, "R": 0, "E": 0},
        supported_mask=1, evaluable_mask=1, passed_mask=1, source_missing_mask=0,
        failed_mask=0, evidence_sha256="a" * 64, error_code=None,
    )
    assert rewritten[1]["status"] == str(STATUS_CODES["not_evaluable"])
    assert (output / evidence_path.name).read_bytes() == evidence_path.read_bytes()
