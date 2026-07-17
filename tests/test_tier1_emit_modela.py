import csv
import io

import duckdb

from scoring.normalized_production_snapshot import STATUS_CODES
from scoring.score_production_snapshot import CSV_FIELDS, build_score_digest
from scoring import tier1_emit_modela


def _input_row(*, record_id, evidence_ref="", evidence_sha256=""):
    return {
        "score_run_id": "upstream-run",
        "record_id": record_id,
        "shard_index": "0",
        "source_record_key": record_id,
        "status": str(STATUS_CODES["scored"]),
        "total_score": "20",
        "stewardship_score": "4",
        "harmonization_score": "4",
        "access_score": "4",
        "reusability_score": "4",
        "engagement_score": "4",
        "supported_mask": "31",
        "evaluable_mask": "31",
        "passed_mask": "31",
        "source_missing_mask": "0",
        "failed_mask": "0",
        "evidence_ref": evidence_ref,
        "evidence_sha256": evidence_sha256,
        "score_digest": "upstream-digest-is-replaced-after-rekey",
        "error_code": "",
        "error_ref": "",
    }


def _csv_line(values):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n", quoting=csv.QUOTE_MINIMAL).writerow(values)
    return stream.getvalue()


def test_emit_preserves_evidence_and_keeps_null_evidence_byte_compatible(
    tmp_path, monkeypatch
):
    xwalk_path = tmp_path / "xwalk.duckdb"
    con = duckdb.connect(str(xwalk_path))
    con.execute("CREATE TABLE crosswalk(record_id VARCHAR, acc VARCHAR, repository VARCHAR)")
    con.executemany(
        "INSERT INTO crosswalk VALUES (?, ?, ?)",
        [
            ("production-with-evidence", "native-with-evidence", "sra"),
            ("production-without-evidence", "native-without-evidence", "sra"),
            ("production-tombstone", "native-not-harvested", "sra"),
        ],
    )
    con.close()

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_path = source_dir / "source.csv"
    evidence_hash = "a" * 64
    with source_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(
            _input_row(
                record_id="native-with-evidence",
                evidence_ref="evidence.sra.jsonl#line=19",
                evidence_sha256=evidence_hash,
            )
        )
        writer.writerow(_input_row(record_id="native-without-evidence"))

    monkeypatch.setattr(tier1_emit_modela, "DROP", str(tmp_path))
    monkeypatch.setattr(tier1_emit_modela, "XW", str(xwalk_path))
    run_id = "tier1-0.4.0-sra"
    counts = tier1_emit_modela.emit(
        "sra",
        "sra",
        "acc",
        str(source_dir / "*.csv"),
        1,
        run_id,
        lambda value: value,
    )

    output_path = tmp_path / "scores-prod" / "sra" / "sra-shard-00000-of-00001.csv"
    output_text = output_path.read_text(encoding="utf-8")
    rows = {
        row["record_id"]: row
        for row in csv.DictReader(io.StringIO(output_text, newline=""))
    }

    evidenced = rows["production-with-evidence"]
    assert evidenced["evidence_ref"] == "evidence.sra.jsonl#line=19"
    assert evidenced["evidence_sha256"] == evidence_hash
    assert evidenced["score_digest"] == build_score_digest(
        score_run_id=run_id,
        shard_index=0,
        record_id="production-with-evidence",
        source_record_key="native-with-evidence",
        status="scored",
        total_score=20,
        bucket_scores={"S": 4, "H": 4, "A": 4, "R": 4, "E": 4},
        supported_mask=31,
        evaluable_mask=31,
        passed_mask=31,
        source_missing_mask=0,
        failed_mask=0,
        evidence_sha256=evidence_hash,
        error_code=None,
    )

    null_digest = build_score_digest(
        score_run_id=run_id,
        shard_index=0,
        record_id="production-without-evidence",
        source_record_key="native-without-evidence",
        status="scored",
        total_score=20,
        bucket_scores={"S": 4, "H": 4, "A": 4, "R": 4, "E": 4},
        supported_mask=31,
        evaluable_mask=31,
        passed_mask=31,
        source_missing_mask=0,
        failed_mask=0,
        evidence_sha256=None,
        error_code=None,
    )
    legacy_null_line = _csv_line(
        [
            run_id,
            "production-without-evidence",
            0,
            "native-without-evidence",
            STATUS_CODES["scored"],
            20,
            4,
            4,
            4,
            4,
            4,
            31,
            31,
            31,
            0,
            0,
            "",
            "",
            null_digest,
            "",
            "",
        ]
    )
    assert legacy_null_line in output_text.splitlines(keepends=True)

    tombstone = rows["production-tombstone"]
    assert tombstone["status"] == str(STATUS_CODES["unsupported"])
    assert tombstone["evidence_ref"] == ""
    assert tombstone["evidence_sha256"] == ""
    assert counts == {
        "scored": 2,
        "not_evaluable": 0,
        "unsupported": 1,
        "failed": 0,
    }
