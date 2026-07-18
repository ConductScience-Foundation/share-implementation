from __future__ import annotations

import hashlib
import json
import csv

import duckdb
import pytest

from scoring.interpretability import (
    MAP_VERSION,
    accepted_form_ids,
    build_evidence_bundle,
)
from scoring.tier1_score_compat import (
    DEFAULT_FIELDS,
    POLICY_VERSION,
    RUBRIC_VERSION,
    SIGNAL_IDS,
    CompatibilityProfile,
    compatibility_decisions,
    compatibility_scorer,
    profile_for,
)
from scoring.tier1_score import run_repo, scorer_for


OBSERVED_AT = "2026-07-17T00:00:00Z"
SOURCE_URI = "https://example.test/api/records/representative-record"


def _profile(
    *,
    supported_signals=frozenset(SIGNAL_IDS),
    complete_signals=frozenset(SIGNAL_IDS),
    field_map=None,
) -> CompatibilityProfile:
    fields = {
        field
        for signal_fields in DEFAULT_FIELDS.values()
        for field in signal_fields
    }
    if field_map:
        fields.update(
            field
            for signal_fields in field_map.values()
            for field in signal_fields
        )
    return CompatibilityProfile(
        repository_id="representative",
        id_col="record_id",
        supported_signals=frozenset(supported_signals),
        complete_signals=frozenset(complete_signals),
        columns=("record_id", *sorted(fields)),
        field_map={} if field_map is None else field_map,
        source_uri=SOURCE_URI,
        observed_at=OBSERVED_AT,
    )


REPRESENTATIVE_ROW = {
    "record_id": "representative-record",
    "geographic": {"latitude": 40.7128, "longitude": -74.0060},
    "temporal": "2024-01-01/2024-06-30",
    "contributors": [{"name": "Ada Example", "role": "DataCurator"}],
    "subjects": ["neuroscience"],
    "ethics": "The institutional review board approved the study.",
    "methods": "Participants followed the documented acquisition protocol.",
    "contributor_pid": "https://orcid.org/0000-0002-1825-0097",
    "org_pid": "https://ror.org/03yrm5c26",
    "references": ["https://doi.org/10.1000/reference"],
    "description": (
        "This substantive description explains the research question, sampling "
        "process, measurements, variables, and intended analytical use in enough "
        "detail for another researcher to understand and reuse the dataset."
    ),
    "access_status": "open",
    "license": "CC BY 4.0",
    "embargo_date": None,
    "formats": ["csv"],
    "files": [
        "README.md",
        "analysis.py",
        "requirements.txt",
        "measurements.csv",
    ],
    "related_publication": "https://doi.org/10.1000/article",
    "related_data": "https://doi.org/10.1000/dataset",
    "funding": "National Science Foundation award 123456",
    "version": "2.1",
    "community_standard": "BIDS",
}


EXPECTED_FORM_IDS = {
    "S1": "S1.coordinates",
    "S2": "S2.collection-period",
    "S3": "S3.contributor-type",
    "S4": "S4.subject",
    "S5": "S5.ethics-irb",
    "H1": "H1.methodology-field",
    "H2": "H2.orcid",
    "H3": "H3.ror",
    "H4": "H4.reference-list",
    "H5": "H5.substantive-description",
    "A1": "A1.open-access-field",
    "A2": "A2.license-name",
    "A3": "A3.cc-by",
    "A4": "A4.available-now",
    "A5": "A5.open-data-file",
    "R1": "R1.readme",
    "R2": "R2.code-file",
    "R3": "R3.requirements-file",
    "R4": "R4.individual-file-list",
    "R5": "R5.meaningful-filename",
    "E1": "E1.article-doi",
    "E2": "E2.data-relation",
    "E3": "E3.funding-statement",
    "E4": "E4.version-field",
    "E5": "E5.domain-standard",
}


def test_representative_profile_maps_all_25_signals_to_approved_forms():
    decisions = compatibility_decisions(REPRESENTATIVE_ROW, _profile())

    assert tuple(decisions) == SIGNAL_IDS
    assert set(decisions) == set(EXPECTED_FORM_IDS)
    assert all(decision.state == "present" for decision in decisions.values())

    for signal_id, decision in decisions.items():
        assert decision.evidence
        actual_forms = {match.form_id for match in decision.evidence}
        if signal_id == "A5":
            assert actual_forms == {
                "A5.declared-open-data-format",
                "A5.open-data-file",
            }
        else:
            assert actual_forms == {EXPECTED_FORM_IDS[signal_id]}
        for match in decision.evidence:
            match.validate(signal_id)
            assert match.form_id in accepted_form_ids(signal_id)
            assert match.source == SOURCE_URI
            assert match.locator
            assert match.observed_at == OBSERVED_AT


def test_compatibility_scorer_carries_the_beta2_policy_and_evidence_identity():
    scorer = compatibility_scorer(_profile())

    assert scorer.kind == "medium-broad-compatibility"
    assert scorer.rubric_version == RUBRIC_VERSION == "2.0.0-beta.2"
    assert scorer.policy_version == POLICY_VERSION == "2.0.0"
    assert scorer.emit_evidence is True
    assert scorer.builder(REPRESENTATIVE_ROW) == compatibility_decisions(
        REPRESENTATIVE_ROW, _profile()
    )


def test_beta2_registry_receipts_select_the_medium_broad_repository_profile():
    scorer = scorer_for(
        "zenodo",
        captured=[],
        id_col="record_id",
        rubric_version=RUBRIC_VERSION,
        policy_version=POLICY_VERSION,
    )

    assert scorer.kind == "medium-broad-compatibility"
    assert scorer.rubric_version == RUBRIC_VERSION
    assert scorer.policy_version == POLICY_VERSION
    assert scorer.id_col == "doi"
    assert scorer.emit_evidence is True
    assert "files" in scorer.columns


def test_audited_binary_null_is_not_evaluable_for_figshare_collections():
    profile = profile_for("figshare")

    decisions = compatibility_decisions({"native_id": "collection", "A2": None}, profile)

    assert decisions["A2"].state == "not_evaluable"


def test_legacy_registry_receipts_keep_the_historical_scorer_path():
    scorer = scorer_for(
        "zenodo",
        captured=["S1", "S2"],
        id_col="record_id",
        rubric_version="2.0.0-beta.1",
        policy_version="1.0.0",
    )

    assert scorer.kind == "zenodo"
    assert scorer.rubric_version == "2.0.0-beta.1"
    assert scorer.policy_version == "1.0.0"
    assert scorer.emit_evidence is False


def test_identity_join_scores_the_exact_production_universe_and_retains_missing_rows(tmp_path):
    snapshot_path = tmp_path / "source.duckdb"
    con = duckdb.connect(str(snapshot_path))
    con.execute("CREATE TABLE evidence(native_id VARCHAR, S4 INTEGER)")
    con.execute("INSERT INTO evidence VALUES ('native-a', 1)")
    con.close()

    sidecar_path = tmp_path / "files.duckdb"
    con = duckdb.connect(str(sidecar_path))
    con.execute("CREATE TABLE record_files(native_id VARCHAR, file_name VARCHAR)")
    con.execute("INSERT INTO record_files VALUES ('native-a', 'measurements.csv')")
    con.close()

    xwalk_path = tmp_path / "xwalk.duckdb"
    con = duckdb.connect(str(xwalk_path))
    con.execute(
        "CREATE TABLE crosswalk(record_id VARCHAR, repository VARCHAR, acc VARCHAR)"
    )
    con.executemany(
        "INSERT INTO crosswalk VALUES (?, 'Fixture', ?)",
        [("production-a", "native-a"), ("production-missing", "native-missing")],
    )
    con.close()

    profile = CompatibilityProfile(
        repository_id="fixture",
        id_col="native_id",
        supported_signals=frozenset({"S4", "R5"}),
        complete_signals=frozenset({"S4", "R5"}),
        not_evaluable_signals=frozenset(),
        columns=("native_id", "S4", "files"),
        field_map={"S4": ("S4",), "R5": ("files",)},
        source_uri=SOURCE_URI,
        observed_at=OBSERVED_AT,
        form_map={"S4": {"S4": "S4.subject"}},
        binary_signals=frozenset({"S4"}),
    )
    output_dir = tmp_path / "out"
    manifest = run_repo(
        repo="fixture",
        snapshot_path=str(snapshot_path),
        table="evidence",
        scorer=compatibility_scorer(profile),
        out_dir=output_dir,
        score_run_id="tier1-0.4.0-fixture",
        shard_count=1,
        identity_join={
            "xwalk_path": str(xwalk_path),
            "repository_label": "Fixture",
            "source_join_column": "native_id",
            "xwalk_join_column": "acc",
            "xwalk_source_key_column": "acc",
            "sidecar": {
                "path": str(sidecar_path),
                "table": "record_files",
                "source_join_column": "native_id",
                "sidecar_join_column": "native_id",
                "value_column": "file_name",
                "output_column": "files",
            },
        },
        expected_input_records=2,
    )

    output = next(output_dir.glob("fixture-shard-*.csv"))
    rows = {row["record_id"]: row for row in csv.DictReader(output.open())}
    assert set(rows) == {"production-a", "production-missing"}
    assert rows["production-a"]["source_record_key"] == "native-a"
    assert rows["production-a"]["total_score"] == "8"
    assert int(rows["production-missing"]["source_missing_mask"]) > 0
    assert manifest["counts"]["input_records"] == 2
    assert manifest["snapshot"]["identity_join"]["repository_label"] == "Fixture"


@pytest.mark.parametrize(
    ("signal_id", "row"),
    [
        ("H5", {"description": "<p>Short description.</p>"}),
        ("A1", {"access_status": "restricted"}),
        ("A2", {"license": "Custom terms may apply"}),
        ("A3", {"license": "CC BY-NC 4.0"}),
        ("A5", {"formats": ["xlsx", "pdf"], "files": ["paper.pdf"]}),
    ],
)
def test_near_misses_do_not_emit_positive_evidence(signal_id, row):
    profile = _profile(
        supported_signals={signal_id},
        complete_signals={signal_id},
    )

    decision = compatibility_decisions(row, profile)[signal_id]

    assert decision.state == "absent"
    assert decision.evidence == ()


@pytest.mark.parametrize(
    ("signal_id", "field_map", "row"),
    [
        ("S1", None, {"geographic": "x"}),
        ("H1", None, {"methods": "x"}),
        ("H2", None, {"contributor_pid": "Ada Lovelace"}),
        ("H3", None, {"org_pid": "Harvard University"}),
        ("E5", None, {"community_standard": "https://schema.org/Dataset"}),
        ("A5", None, {"formats": [], "files": ["metadata.json"]}),
    ],
)
def test_explicit_proxy_exclusions_stay_absent(signal_id, field_map, row):
    profile = _profile(
        supported_signals={signal_id},
        complete_signals={signal_id},
        field_map=field_map,
    )
    assert compatibility_decisions(row, profile)[signal_id].state == "absent"


def test_any_of_checks_later_fields_and_receipts_name_the_proving_field():
    profile = _profile(
        supported_signals={"A5"},
        complete_signals={"A5"},
    )
    decision = compatibility_decisions(
        {"formats": ["xlsx"], "files": ["data.csv"]}, profile
    )["A5"]
    assert decision.state == "present"
    assert [(match.form_id, match.locator) for match in decision.evidence] == [
        ("A5.open-data-file", "files")
    ]


def test_partial_r_harvest_does_not_turn_an_empty_placeholder_into_absence():
    profile = _profile(
        supported_signals={"R1", "R2", "R3", "R4", "R5"},
        complete_signals=set(),
    )
    decisions = compatibility_decisions({"files": []}, profile)
    assert all(decisions[signal_id].state == "source_missing" for signal_id in ("R1", "R2", "R3", "R4", "R5"))


def test_missing_source_and_completely_observed_absence_are_distinct():
    profile = _profile(supported_signals={"S4"}, complete_signals={"S4"})

    missing = compatibility_decisions({}, profile)["S4"]
    complete_absence = compatibility_decisions({"subjects": []}, profile)["S4"]

    assert missing.state == "source_missing"
    assert complete_absence.state == "absent"
    assert missing.evidence == complete_absence.evidence == ()


def test_observed_empty_r_surface_is_absent_but_unavailable_r_is_missing():
    profile = _profile(
        supported_signals={"R1", "R2", "R3", "R4", "R5"},
        complete_signals={"R1", "R2", "R3", "R4", "R5"},
    )

    missing = compatibility_decisions({}, profile)
    complete_absence = compatibility_decisions({"files": []}, profile)

    for signal_id in ("R1", "R2", "R3", "R4", "R5"):
        assert missing[signal_id].state == "source_missing"
        assert complete_absence[signal_id].state == "absent"
        assert missing[signal_id].evidence == ()
        assert complete_absence[signal_id].evidence == ()


def test_bare_author_list_is_not_an_s3_contributor_role_proxy():
    profile = _profile(
        supported_signals={"S3"},
        complete_signals={"S3"},
        field_map={"S3": ("authors",)},
    )

    decision = compatibility_decisions(
        {"authors": [{"name": "Ada Example"}]},
        profile,
    )["S3"]

    assert decision.state == "absent"
    assert decision.evidence == ()


def test_positive_decisions_build_valid_self_hashing_evidence_receipts():
    decisions = compatibility_decisions(REPRESENTATIVE_ROW, _profile())
    bundle, payload, digest = build_evidence_bundle(
        REPRESENTATIVE_ROW["record_id"], decisions
    )

    assert json.loads(payload) == bundle
    assert digest == hashlib.sha256(payload).hexdigest()
    assert bundle["interpretability_map"] == {
        "name": "share2-interpretability-map",
        "version": MAP_VERSION,
    }
    assert set(bundle["signals"]) == set(SIGNAL_IDS)

    for signal_id, signal in bundle["signals"].items():
        assert signal["state"] == "present"
        assert signal["evidence"]
        for receipt in signal["evidence"]:
            assert set(receipt) == {
                "content_sha256",
                "form_id",
                "kind",
                "source_uri",
                "locator",
                "mapping_version",
                "observed_at",
                "note",
            }
            assert receipt["form_id"] in accepted_form_ids(signal_id)
            assert receipt["source_uri"] == SOURCE_URI
            assert receipt["locator"]
            assert receipt["observed_at"] == OBSERVED_AT
            assert receipt["mapping_version"] == MAP_VERSION

    for signal_id, decision in decisions.items():
        for match in decision.evidence:
            receipt = match.result_receipt()
            assert receipt["locator"].startswith(f"{match.form_id}#")
            assert receipt["note"].startswith(
                f"interpretability-map={MAP_VERSION}"
            )
