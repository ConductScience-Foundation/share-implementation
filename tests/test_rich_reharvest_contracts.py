import json
import re
from pathlib import Path

from scoring.normalized_production_snapshot import STATUS_CODES
from scoring.share2_candidate import candidate_signal_ids
from scoring.tier1_score import (
    canonical_states,
    edi_states,
    openaire_states,
    score_unsupported_record,
    zenodo_states,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
SNAPSHOT_PATH = CONTRACTS / "rich-reharvest-snapshot-1.0.0.json"
POLICIES_PATH = CONTRACTS / "rich-reharvest-policies-1.0.0.json"
AUDIT_PATH = CONTRACTS / "rich-reharvest-source-audit-1.0.0.json"
SIGNAL_IDS = tuple(candidate_signal_ids())
SIGNAL_SET = set(SIGNAL_IDS)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_rich_contracts_are_machine_portable_and_placeholder_free():
    for path in (SNAPSHOT_PATH, POLICIES_PATH, AUDIT_PATH):
        raw = path.read_text(encoding="utf-8")
        assert json.loads(raw)
        assert not re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/]", raw)
        assert "/Users/" not in raw
        assert "/home/" not in raw
        assert "pending-compose" not in raw
        assert not re.search(r"<(?:[^>]+)>", raw)
        assert not re.search(r"\b(?:TBD|TODO)\b", raw, re.IGNORECASE)


def test_rich_contract_identities_and_frozen_repository_order_agree():
    snapshot = load(SNAPSHOT_PATH)
    policies = load(POLICIES_PATH)
    audit = load(AUDIT_PATH)

    assert snapshot["x-source-schema"]["name"] == "sharescore-rich-reharvest-snapshot"
    assert snapshot["x-source-schema"]["version"] == "1.0.0"
    assert policies["policy_contract"]["name"] == "sharescore-rich-reharvest-policies"
    assert policies["policy_contract"]["version"] == "1.0.0"
    assert audit["audit_contract"]["name"] == "sharescore-rich-reharvest-source-audit"
    assert audit["audit_contract"]["version"] == "1.0.0"

    snapshot_repositories = snapshot["x-source-schema"]["repositories"]
    policy_repositories = policies["repositories"]
    audit_repositories = audit["repositories"]
    expected_order = snapshot["x-source-schema"]["repository_order"]
    assert [item["database_label"] for item in snapshot_repositories] == expected_order
    assert [item["database_label"] for item in policy_repositories] == expected_order
    assert [item["database_label"] for item in audit_repositories] == expected_order
    assert len(expected_order) == 11
    assert sum(item["eligible_record_count"] for item in snapshot_repositories) == 76_402_788
    assert sum(item["eligible_record_count"] for item in policy_repositories) == 76_402_788
    assert sum(item["eligible"] for item in audit_repositories) == 76_402_788


def test_policy_signal_partitions_and_ceilings_are_complete():
    policies = load(POLICIES_PATH)
    for repository in policies["repositories"]:
        executable = set(repository["executable_supported_signals"])
        not_evaluable = set(repository["always_not_evaluable_signals"])
        unsupported = set(repository["unsupported_signals"])
        assert not executable & not_evaluable
        assert not executable & unsupported
        assert not not_evaluable & unsupported
        assert executable | not_evaluable | unsupported == SIGNAL_SET
        assert repository["support_ceiling"] == 4 * len(executable)
        assert set(repository["evidence_fields"]) == executable
        assert not executable & {"R1", "R2", "R3", "R4", "R5"}


def test_policy_profiles_match_tier1_score_state_builders():
    policies = load(POLICIES_PATH)
    for repository in policies["repositories"]:
        profile = repository["scorer_profile"]
        executable = frozenset(repository["executable_supported_signals"])
        expected_not_evaluable = set(repository["always_not_evaluable_signals"])
        if profile == "canonical-presence-v1":
            row = {
                field: "observed"
                for fields in repository["evidence_fields"].values()
                for field in fields
            }
            states = canonical_states(row, executable)
        elif profile == "openaire-audited-v1":
            states = openaire_states(
                {
                    "has_subjects": True,
                    "has_descriptions": True,
                    "best_access_right_label": "open",
                    "license": "cc-by-4.0",
                    "formats": ["text/csv"],
                }
            )
        elif profile == "zenodo-audited-v1":
            states = zenodo_states(
                {
                    "locations": True,
                    "dates": True,
                    "authors": ["author"],
                    "keywords": ["keyword"],
                    "method": "method",
                    "reference": ["reference"],
                    "description": "description",
                    "access_right": "open",
                    "license_id": "cc-by-4.0",
                    "related_identifiers": True,
                    "supplement_tie": False,
                    "grants": True,
                    "version": "1.0.0",
                }
            )
        elif profile == "edi-binary-flags-v1":
            states = edi_states({signal: 1 for signal in executable}, executable)
        else:
            assert profile == "repository-unsupported-v1"
            states = None

        if states is not None:
            assert {signal for signal, state in states.items() if state == "present"} == set(executable)
            assert {
                signal for signal, state in states.items() if state == "not_evaluable"
            } == expected_not_evaluable
            assert set(states) == SIGNAL_SET


def test_unsupported_record_primitive_is_a_zero_mask_tombstone():
    row = score_unsupported_record(
        record_id="production-record-id",
        source_record_key="native-source-key",
        score_run_id="00000000-0000-4000-8000-000000000001",
        shard_index=3,
        reason="native_key_absent_from_rich_harvest",
    )
    assert row["status"] == STATUS_CODES["unsupported"]
    assert row["total_score"] == 0
    assert row["source_record_key"] == "native-source-key"
    assert row["supported_mask"] == 0
    assert row["evaluable_mask"] == 0
    assert row["passed_mask"] == 0
    assert row["source_missing_mask"] == 0
    assert row["failed_mask"] == 0
    assert re.fullmatch(r"[0-9a-f]{64}", row["score_digest"])


def test_final_join_disposition_reconciles_without_not_evaluable_rows():
    audit = load(AUDIT_PATH)
    disposition = audit["scoring_disposition"]
    assert disposition == {
        "eligible": 76_402_788,
        "scored": 76_401_346,
        "unsupported": 1_442,
        "unsupported_repository_level": 64,
        "unsupported_native_key_absent": 1_378,
        "not_evaluable": 0,
        "failed": 0,
        "coverage_equation": "eligible = scored + unsupported + not_evaluable + failed",
        "coverage_total": 76_402_788,
        "valid": True,
    }
    assert disposition["unsupported"] == (
        disposition["unsupported_repository_level"]
        + disposition["unsupported_native_key_absent"]
    )
    assert disposition["eligible"] == (
        disposition["scored"]
        + disposition["unsupported"]
        + disposition["not_evaluable"]
        + disposition["failed"]
    )

    expected_tombstones = {
        "sra": 782,
        "ClinicalTrials.gov": 8,
        "geo": 43,
        "dryad": 60,
        "nasa": 186,
        "OpenNeuro": 299,
    }
    observed = {
        item["database_label"]: item["unsupported_native_key_absent"]
        for item in audit["repositories"]
        if item["unsupported_native_key_absent"]
    }
    assert observed == expected_tombstones
