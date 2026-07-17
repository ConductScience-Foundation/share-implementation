from __future__ import annotations

import csv
import hashlib
import json
from collections import OrderedDict

import duckdb

from scoring.interpretability import RuleDecision, RuleMatch
from scoring.normalized_production_snapshot import STATUS_CODES
from scoring.score_production_snapshot import build_score_digest
from scoring.tier1_score import RepoScorer, SIGNAL_IDS, run_repo, score_row
from scoring.tier1_validate import validate_repo


def _decisions(row):
    state = row["terminal_state"]
    decisions = OrderedDict(
        (signal_id, RuleDecision("unsupported")) for signal_id in SIGNAL_IDS
    )
    evidence = ()
    if state == "present":
        evidence = (
            RuleMatch(
                form_id="S1.place",
                source="https://example.test/records/present-record",
                locator="metadata.spatial_coverage",
                matched=True,
                observed_at="2026-07-17T00:00:00Z",
                sha256="a" * 64,
            ),
        )
    decisions["S1"] = RuleDecision(state, evidence)
    return decisions


def _read_score_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["record_id"]: row for row in csv.DictReader(stream)}


def test_evidence_enabled_run_emits_beta2_identity_and_terminal_semantics(tmp_path):
    snapshot_path = tmp_path / "snapshot.duckdb"
    con = duckdb.connect(str(snapshot_path))
    con.execute("CREATE TABLE records(record_id VARCHAR, terminal_state VARCHAR)")
    con.executemany(
        "INSERT INTO records VALUES (?, ?)",
        [
            ("present-record", "present"),
            ("absent-record", "absent"),
            ("unsupported-record", "unsupported"),
            ("not-evaluable-record", "not_evaluable"),
            ("source-missing-record", "source_missing"),
            ("failed-record", "failed"),
        ],
    )
    con.close()

    scorer = RepoScorer(
        kind="interpretability-test",
        id_col="record_id",
        columns=["terminal_state"],
        builder=_decisions,
        emit_evidence=True,
        rubric_version="2.0.0-beta.2",
        policy_version="2.0.0",
    )
    out_dir = tmp_path / "scores"
    manifest = run_repo(
        repo="testrepo",
        snapshot_path=str(snapshot_path),
        table="records",
        scorer=scorer,
        out_dir=out_dir,
        score_run_id="tier1-interpretability-test",
        shard_count=1,
        batch_size=2,
    )

    assert manifest["manifest_contract"] == {
        "name": "tier1-record-scores-manifest",
        "version": "2.0.0",
    }
    assert manifest["rubric_version"] == "2.0.0-beta.2"
    assert manifest["snapshot"]["policy_version"] == "2.0.0"
    assert manifest["evidence"]["contract"] == {
        "name": "share-score-evidence",
        "version": "1.0.0",
        "schema_sha256": "81f2a93d9326e7727f5e287d4097dfb8b6ccda1fc718a7e8bfe88e8b9b99325c",
    }
    assert manifest["evidence"]["interpretability_map_version"] == "1.0.0"
    assert manifest["evidence"]["row_count"] == 1
    assert manifest["counts"] == {
        "input_records": 6,
        "terminal_rows": 6,
        "scored": 2,
        "unsupported": 1,
        "not_evaluable": 2,
        "failed": 1,
        "source_missing_records": 1,
        "dead_letter_rows": 0,
    }

    score_path = out_dir / "testrepo-shard-00000-of-00001.csv"
    rows = _read_score_rows(score_path)
    present = rows["present-record"]
    evidence_path = out_dir / "testrepo-shard-00000-of-00001.evidence.jsonl"
    evidence_lines = evidence_path.read_bytes().splitlines()
    assert len(evidence_lines) == 1
    evidence_digest = hashlib.sha256(evidence_lines[0]).hexdigest()
    evidence = json.loads(evidence_lines[0])

    assert evidence["record_id"] == "present-record"
    assert evidence["interpretability_map"] == {
        "name": "share2-interpretability-map",
        "version": "1.0.0",
    }
    assert evidence["signals"]["S1"] == {
        "state": "present",
        "evidence": [
                {
                    "content_sha256": "a" * 64,
                    "form_id": "S1.place",
                    "kind": "source_field",
                    "source_uri": "https://example.test/records/present-record",
                    "locator": "metadata.spatial_coverage",
                    "mapping_version": "1.0.0",
                    "observed_at": "2026-07-17T00:00:00Z",
                    "note": None,
                }
        ],
    }
    assert present["evidence_sha256"] == evidence_digest
    assert present["evidence_ref"] == (
        f"{evidence_path.name}#sha256={evidence_digest}"
    )
    assert manifest["evidence"]["sidecars"][0]["sha256"] == hashlib.sha256(
        evidence_path.read_bytes()
    ).hexdigest()
    assert present["score_digest"] == build_score_digest(
        score_run_id="tier1-interpretability-test",
        shard_index=0,
        record_id="present-record",
        source_record_key="present-record",
        status="scored",
        total_score=4,
        bucket_scores={"S": 4, "H": 0, "A": 0, "R": 0, "E": 0},
        supported_mask=1,
        evaluable_mask=1,
        passed_mask=1,
        source_missing_mask=0,
        failed_mask=0,
        evidence_sha256=evidence_digest,
        error_code=None,
    )

    assert rows["absent-record"]["status"] == str(STATUS_CODES["scored"])
    assert rows["absent-record"]["total_score"] == "0"
    assert rows["absent-record"]["supported_mask"] == "1"
    assert rows["absent-record"]["evaluable_mask"] == "1"
    assert rows["absent-record"]["passed_mask"] == "0"

    assert rows["unsupported-record"]["status"] == str(
        STATUS_CODES["unsupported"]
    )
    assert rows["unsupported-record"]["supported_mask"] == "0"

    assert rows["not-evaluable-record"]["status"] == str(
        STATUS_CODES["not_evaluable"]
    )
    assert rows["not-evaluable-record"]["supported_mask"] == "1"
    assert rows["not-evaluable-record"]["evaluable_mask"] == "0"
    assert rows["not-evaluable-record"]["source_missing_mask"] == "0"

    assert rows["source-missing-record"]["status"] == str(
        STATUS_CODES["not_evaluable"]
    )
    assert rows["source-missing-record"]["source_missing_mask"] == "1"

    assert rows["failed-record"]["status"] == str(STATUS_CODES["failed"])
    assert rows["failed-record"]["failed_mask"] == "1"

    for record_id, row in rows.items():
        if record_id != "present-record":
            assert row["evidence_ref"] == ""
            assert row["evidence_sha256"] == ""

    validation = validate_repo(out_dir, canonical_sample=100)
    assert validation["reconciled"] is True
    assert validation["canonical_checked"] == 0
    assert validation["canonical_full"] is False


def test_legacy_score_row_keeps_null_evidence_and_digest_compatibility():
    states = OrderedDict((signal_id, "unsupported") for signal_id in SIGNAL_IDS)
    states["S1"] = "present"

    row = score_row(
        states,
        record_id="legacy-record",
        score_run_id="legacy-run",
        shard_index=7,
    )

    assert row["evidence_ref"] is None
    assert row["evidence_sha256"] is None
    assert row["score_digest"] == build_score_digest(
        score_run_id="legacy-run",
        shard_index=7,
        record_id="legacy-record",
        source_record_key="legacy-record",
        status="scored",
        total_score=4,
        bucket_scores={"S": 4, "H": 0, "A": 0, "R": 0, "E": 0},
        supported_mask=1,
        evaluable_mask=1,
        passed_mask=1,
        source_missing_mask=0,
        failed_mask=0,
        evidence_sha256=None,
        error_code=None,
    )
