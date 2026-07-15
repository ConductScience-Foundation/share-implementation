import copy
import json
from decimal import Decimal
from pathlib import Path

import pytest

from scoring.openaire_native import EXPECTED_FROZEN_IDS
from scoring.pilot_openaire_native import (
    BYTES_PER_TIB,
    COVERAGE_SQL_PATH,
    EXTRACT_SQL_PATH,
    HARD_COST_CAP_USD,
    OpenAIRENativeBudgetError,
    OpenAIRENativeCheckpointError,
    OpenAIRENativePilotError,
    PilotConfig,
    QueryResult,
    UNMATCHED_NAMESPACES_SQL_PATH,
    VALIDATE_SQL_PATH,
    _parser,
    bytes_to_usd,
    max_bytes_for_cost,
    render_query,
    run_coverage_pilot,
)


MANIFEST_SHA = "a" * 64


def _validation_row(**overrides):
    row = {
        "frozen_row_count": EXPECTED_FROZEN_IDS,
        "frozen_distinct_id_count": EXPECTED_FROZEN_IDS,
        "frozen_invalid_id_count": 0,
        "frozen_non_ascii_id_count": 0,
        "native_row_count": 86_236_354,
        "native_distinct_id_count": 86_236_354,
        "native_invalid_id_count": 0,
    }
    row.update(overrides)
    return row


def _coverage_row(**overrides):
    row = {
        "joined_row_count": EXPECTED_FROZEN_IDS,
        "matched_native_count": EXPECTED_FROZEN_IDS,
        "unmatched_frozen_count": 0,
        "best_coar_access_count": 40_000_000,
        "instance_coar_access_count": 41_000_000,
        "explicit_license_count": 39_000_000,
        "recognized_license_candidate_count": 38_000_000,
        "substantive_description_candidate_count": 47_000_000,
        "controlled_subject_candidate_count": 35_000_000,
        "contributor_pid_candidate_count": 12_000_000,
        "embargo_end_date_count": 10_000,
        "malformed_best_access_count": 0,
        "malformed_instances_count": 0,
        "malformed_descriptions_count": 0,
        "malformed_subjects_count": 0,
        "malformed_authors_count": 0,
    }
    row.update(overrides)
    return row


class FakeBackend:
    def __init__(
        self,
        *,
        validation_row=None,
        coverage_row=None,
        validate_dry_bytes=1_000,
        coverage_dry_bytes=2_000,
        validate_billed_bytes=1_000,
        coverage_billed_bytes=2_000,
        fail_on_call=False,
    ):
        self.validation_row = validation_row or _validation_row()
        self.coverage_row = coverage_row or _coverage_row()
        self.validate_dry_bytes = validate_dry_bytes
        self.coverage_dry_bytes = coverage_dry_bytes
        self.validate_billed_bytes = validate_billed_bytes
        self.coverage_billed_bytes = coverage_billed_bytes
        self.fail_on_call = fail_on_call
        self.calls = []

    def dry_run(self, spec, *, maximum_bytes_billed, job_id):
        if self.fail_on_call:
            raise AssertionError("backend should not have been called")
        self.calls.append(("dry", spec.name, maximum_bytes_billed, job_id))
        byte_count = (
            self.validate_dry_bytes
            if spec.name == "validate"
            else self.coverage_dry_bytes
        )
        return QueryResult(job_id, byte_count, 0)

    def execute(self, spec, *, maximum_bytes_billed, job_id):
        if self.fail_on_call:
            raise AssertionError("backend should not have been called")
        self.calls.append(("execute", spec.name, maximum_bytes_billed, job_id))
        if spec.name == "validate":
            row = self.validation_row
            byte_count = self.validate_billed_bytes
        else:
            row = self.coverage_row
            byte_count = self.coverage_billed_bytes
        return QueryResult(job_id, byte_count, byte_count, (row,))


def _config(tmp_path, **overrides):
    values = {
        "billing_project": "conductscience",
        "frozen_table": "conductscience.share2.frozen_openaire_ids",
        "frozen_manifest_sha256": MANIFEST_SHA,
        "run_id": "pilot-test",
        "evaluation_time": "2026-07-15T12:00:00Z",
        "output_dir": tmp_path,
    }
    values.update(overrides)
    return PilotConfig(**values)


@pytest.mark.parametrize(
    "evaluation_time",
    ["2026-07-15T12:00:00", "2026-07-15T08:00:00-04:00", "not-a-time"],
)
def test_config_requires_canonical_utc_evaluation_time(tmp_path, evaluation_time):
    with pytest.raises(OpenAIRENativePilotError, match="evaluation_time"):
        _config(tmp_path, evaluation_time=evaluation_time).validate()


def test_cost_math_is_exact_and_hard_cap_is_two_dollars():
    assert bytes_to_usd(BYTES_PER_TIB, Decimal("6.25")) == Decimal("6.25")
    assert max_bytes_for_cost(Decimal("2.00"), Decimal("6.25")) == 351_843_720_888
    assert HARD_COST_CAP_USD == Decimal("2.00")


def test_sql_templates_render_only_validated_identifiers():
    for path in (
        VALIDATE_SQL_PATH,
        COVERAGE_SQL_PATH,
        EXTRACT_SQL_PATH,
        UNMATCHED_NAMESPACES_SQL_PATH,
    ):
        query = render_query(
            path,
            source_table="openaire-graph.oag_v10_6_0.datasets",
            frozen_table="conductscience.share2.frozen_ids",
        )
        assert "{{" not in query
        assert "`conductscience.share2.frozen_ids`" in query
        assert "`openaire-graph.oag_v10_6_0.datasets`" in query

    with pytest.raises(OpenAIRENativePilotError, match="BigQuery identifier"):
        render_query(
            COVERAGE_SQL_PATH,
            source_table="openaire-graph.oag_v10_6_0.datasets; DROP TABLE x",
            frozen_table="conductscience.share2.frozen_ids",
        )


def test_coverage_query_is_exact_id_only_and_excludes_relations_and_date_shortcuts():
    query = COVERAGE_SQL_PATH.read_text(encoding="utf-8")
    assert "ON n.id = f.id" in query
    assert "relations" not in query.casefold()
    assert "publicationDate" not in query
    assert "dateOfCollection" not in query
    assert "doi" not in query.casefold()


def test_unmatched_namespace_diagnostic_is_aggregate_and_exact_id_only():
    query = UNMATCHED_NAMESPACES_SQL_PATH.read_text(encoding="utf-8")
    assert "ON n.id = f.id" in query
    assert "LIMIT 30" in query
    assert "LOWER(" not in query
    assert "REGEXP_REPLACE" not in query


def test_successful_pilot_is_checkpointed_and_receipted(tmp_path):
    backend = FakeBackend()
    receipt = run_coverage_pilot(_config(tmp_path), backend=backend)
    assert receipt["status"] == "passed"
    assert receipt["coverage"]["matched_native_count"] == EXPECTED_FROZEN_IDS
    assert receipt["budget"]["actual_bytes_billed"] == 3_000
    assert receipt["full_export_executed"] is False
    assert len(receipt["receipt_sha256"]) == 64
    assert [call[:2] for call in backend.calls] == [
        ("dry", "validate"),
        ("dry", "coverage"),
        ("execute", "validate"),
        ("execute", "coverage"),
    ]
    checkpoint = json.loads(
        (tmp_path / "pilot-test.checkpoint.json").read_text(encoding="utf-8")
    )
    assert checkpoint["stages"]["publish_receipt"]["status"] == "passed"
    published = json.loads(
        (tmp_path / "pilot-test.coverage-receipt.json").read_text(encoding="utf-8")
    )
    assert published == receipt


def test_resume_reuses_all_completed_idempotent_stages(tmp_path):
    first = run_coverage_pilot(_config(tmp_path), backend=FakeBackend())
    second = run_coverage_pilot(
        _config(tmp_path), backend=FakeBackend(fail_on_call=True), resume=True
    )
    assert first == second


def test_checkpoint_refuses_different_immutable_inputs(tmp_path):
    run_coverage_pilot(_config(tmp_path), backend=FakeBackend())
    changed = _config(tmp_path, frozen_manifest_sha256="b" * 64)
    with pytest.raises(OpenAIRENativeCheckpointError, match="fingerprint"):
        run_coverage_pilot(changed, backend=FakeBackend(), resume=True)


def test_aggregate_dry_run_budget_refuses_before_any_billed_query(tmp_path):
    backend = FakeBackend(
        validate_dry_bytes=200_000_000_000,
        coverage_dry_bytes=200_000_000_000,
    )
    with pytest.raises(OpenAIRENativeBudgetError, match="dry-run estimate"):
        run_coverage_pilot(_config(tmp_path), backend=backend)
    assert [call[0] for call in backend.calls] == ["dry", "dry"]
    dead_letters = (
        tmp_path / "pilot-test.dead-letters.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(dead_letters) == 1
    assert json.loads(dead_letters[0])["error_type"] == "OpenAIRENativeBudgetError"


def test_per_query_maximum_cannot_exceed_hard_run_cost_cap(tmp_path):
    too_high = max_bytes_for_cost(Decimal("2.00"), Decimal("6.25")) + 1
    with pytest.raises(OpenAIRENativeBudgetError, match="maximum_bytes_billed"):
        _config(tmp_path, maximum_bytes_billed=too_high).validate()


def test_execute_queries_share_one_cumulative_run_byte_ceiling(tmp_path):
    run_ceiling = max_bytes_for_cost(Decimal("2.00"), Decimal("6.25"))
    validation_billed = 190_000_000_000
    backend = FakeBackend(
        validate_billed_bytes=validation_billed,
        coverage_billed_bytes=1_000,
    )
    receipt = run_coverage_pilot(_config(tmp_path), backend=backend)
    execute_calls = [call for call in backend.calls if call[0] == "execute"]
    assert execute_calls[0][2] == 200_000_000_000
    assert execute_calls[1][2] == run_ceiling - validation_billed
    assert receipt["budget"]["maximum_bytes_billed_for_run"] == run_ceiling


def test_frozen_count_drift_fails_before_coverage_execution(tmp_path):
    invalid = _validation_row(frozen_row_count=EXPECTED_FROZEN_IDS - 1)
    backend = FakeBackend(validation_row=invalid)
    with pytest.raises(OpenAIRENativePilotError, match="frozen row count"):
        run_coverage_pilot(_config(tmp_path), backend=backend)
    assert [call[:2] for call in backend.calls] == [
        ("dry", "validate"),
        ("dry", "coverage"),
        ("execute", "validate"),
    ]


def test_unmatched_frozen_ids_publish_a_blocked_coverage_receipt(tmp_path):
    coverage = _coverage_row(
        matched_native_count=EXPECTED_FROZEN_IDS - 7,
        unmatched_frozen_count=7,
    )
    receipt = run_coverage_pilot(
        _config(tmp_path), backend=FakeBackend(coverage_row=coverage)
    )
    assert receipt["status"] == "blocked"
    assert any("7 frozen IDs" in issue for issue in receipt["issues"])


def test_dry_run_only_never_executes_or_claims_coverage(tmp_path):
    backend = FakeBackend()
    receipt = run_coverage_pilot(
        _config(tmp_path), backend=backend, dry_run_only=True
    )
    assert receipt["status"] == "dry_run_only"
    assert "coverage" not in receipt
    assert [call[0] for call in backend.calls] == ["dry", "dry"]


def test_cli_has_no_full_export_option():
    options = {
        option
        for action in _parser()._actions
        for option in action.option_strings
    }
    assert "--full-export" not in options
    assert "--extract" not in options
