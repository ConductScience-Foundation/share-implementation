from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
BETA1_PATH = CONTRACTS / "share-rubric-2.0.0-beta.1.json"
BETA2_PATH = CONTRACTS / "share-rubric-2.0.0-beta.2.json"
MAP_PATH = CONTRACTS / "share2-interpretability-map-1.0.0.json"
EVIDENCE_SCHEMA_PATH = CONTRACTS / "share-score-evidence-1.0.0.json"

BETA1_FILE_SHA256 = "18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b"
BETA2_FILE_SHA256 = "761bdfd6971bb1882ddff65ad115440be22aff33eb1b8f4a0d2bc6728458d68a"
MAP_FILE_SHA256 = "0d707e6edcb808a69c0c5a4389cfd5fa4b677042804fdb8235d1651ee4b5a88d"
EVIDENCE_SCHEMA_FILE_SHA256 = "81f2a93d9326e7727f5e287d4097dfb8b6ccda1fc718a7e8bfe88e8b9b99325c"
SIGNAL_ID_SHA256 = "2d71498895ccafbca8bcb80122f165222f9b7baa4809a41cf0903d099a29e012"
BETA1_SEMANTIC_SHA256 = "f0560741d2014d541a6a5f322985613e92b5c997d4128145f64c7b915e9438a8"
BETA2_SEMANTIC_SHA256 = "18a7ad85ce8e31cee4d5a9d1b8149bb3a41eea6c82e60eb3cf9cc5a0cd156779"
MAP_SEMANTIC_SHA256 = "e785a36d1bf74da4344850b307b0eb54728636010fe1ae862bab1b8f5109e142"

EXPECTED_SIGNAL_IDS = [
    f"{bucket}{number}" for bucket in "SHARE" for number in range(1, 6)
]
EXPECTED_FORM_IDS = {
    "S1": {"S1.coordinates", "S1.place", "S1.spatial-keyword", "S1.coverage-text"},
    "S2": {"S2.temporal-range", "S2.collection-period", "S2.study-period", "S2.coverage-text"},
    "S3": {"S3.credit-role", "S3.role-label", "S3.contributor-type", "S3.named-steward"},
    "S4": {"S4.subject", "S4.keyword-tag", "S4.category", "S4.classification-code", "S4.discipline-topic"},
    "S5": {"S5.ethics-irb", "S5.consent", "S5.data-use-agreement", "S5.sensitive-data-note", "S5.no-approval-required"},
    "H1": {"H1.methods-section", "H1.linked-protocol", "H1.procedural-documentation", "H1.methodology-field", "H1.procedural-codebook"},
    "H2": {"H2.orcid", "H2.isni", "H2.recognized-person-pid"},
    "H3": {"H3.ror", "H3.grid", "H3.ringgold", "H3.crossref-funder-id", "H3.resolved-affiliation-pid"},
    "H4": {"H4.reference-list", "H4.citation-relation", "H4.bibliography"},
    "H5": {"H5.substantive-description"},
    "A1": {"A1.open-flag", "A1.data-endpoint", "A1.open-access-field", "A1.repository-policy"},
    "A2": {"A2.spdx", "A2.license-name", "A2.license-url", "A2.normalized-rights"},
    "A3": {"A3.cc0", "A3.cc-by", "A3.osi-license", "A3.public-domain", "A3.other-open-reuse-license"},
    "A4": {"A4.not-embargoed", "A4.available-now", "A4.no-embargo-date", "A4.past-embargo-date"},
    "A5": {"A5.open-data-file", "A5.declared-open-data-format", "A5.document-data-pdf"},
    "R1": {"R1.readme", "R1.documentation-file", "R1.docs-folder", "R1.data-dictionary", "R1.codebook", "R1.user-guide", "R1.protocol-file", "R1.project-wiki"},
    "R2": {"R2.code-file", "R2.code-folder", "R2.linked-code-repository"},
    "R3": {"R3.requirements-file", "R3.environment-file", "R3.container-file", "R3.package-manifest", "R3.python-project", "R3.declared-manifest"},
    "R4": {"R4.individual-file-list", "R4.archive-member-listing"},
    "R5": {"R5.meaningful-filename"},
    "E1": {"E1.article-doi", "E1.publication-relation", "E1.journal-reference"},
    "E2": {"E2.linked-dataset", "E2.data-relation", "E2.derivation-relation"},
    "E3": {"E3.funder-name", "E3.grant-award", "E3.funding-statement", "E3.funder-pid"},
    "E4": {"E4.version-field", "E4.versioned-doi", "E4.revision-history"},
    "E5": {"E5.domain-standard", "E5.repository-standard", "E5.metadata-profile"},
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256(payload)


def _rubric_rows(document: dict) -> list[dict]:
    return [
        signal
        for bucket in document["contract"]["buckets"]
        for signal in bucket["signals"]
    ]


def _signal_id_sha256(signal_ids: list[str]) -> str:
    return _canonical_sha256(sorted(signal_ids))


def test_contract_files_have_pinned_canonical_bytes_and_semantic_hashes():
    beta2 = _load(BETA2_PATH)
    interpretability_map = _load(MAP_PATH)

    assert _sha256(BETA2_PATH.read_bytes()) == BETA2_FILE_SHA256
    assert _sha256(MAP_PATH.read_bytes()) == MAP_FILE_SHA256
    assert BETA2_PATH.read_bytes().endswith(b"\n")
    assert MAP_PATH.read_bytes().endswith(b"\n")

    evidence_schema = _load(EVIDENCE_SCHEMA_PATH)
    assert _sha256(EVIDENCE_SCHEMA_PATH.read_bytes()) == EVIDENCE_SCHEMA_FILE_SHA256
    assert evidence_schema["x-evidence-contract-version"] == "1.0.0"
    assert evidence_schema["additionalProperties"] is False

    assert _canonical_sha256(beta2["contract"]) == BETA2_SEMANTIC_SHA256
    assert (
        beta2["fingerprints"]["semantic_contract_sha256"]
        == BETA2_SEMANTIC_SHA256
    )
    assert _canonical_sha256(interpretability_map["map"]) == MAP_SEMANTIC_SHA256
    assert (
        interpretability_map["fingerprints"]["semantic_map_sha256"]
        == MAP_SEMANTIC_SHA256
    )


def test_beta2_retains_the_frozen_25_signal_identity_and_score_math():
    beta2 = _load(BETA2_PATH)
    rows = _rubric_rows(beta2)
    signal_ids = [row["id"] for row in rows]

    assert beta2["contract"]["version"] == "2.0.0-beta.2"
    assert beta2["contract"]["denominator"] == 25
    assert beta2["contract"]["points_per_signal"] == 4
    assert beta2["contract"]["score_range"] == [0, 100]
    assert signal_ids == EXPECTED_SIGNAL_IDS
    assert _signal_id_sha256(signal_ids) == SIGNAL_ID_SHA256
    assert (
        beta2["fingerprints"]["evaluation_signal_id_sha256"]
        == SIGNAL_ID_SHA256
    )
    assert beta2["contract"]["reported_unscored"] == [
        "views",
        "downloads",
        "citations",
        "derivatives",
        "mentions",
    ]


def test_map_freezes_all_25_versioned_any_of_rules_and_approved_forms():
    document = _load(MAP_PATH)
    rules = document["map"]["rules"]

    assert document["map"]["version"] == "1.0.0"
    assert document["map"]["rubric_version"] == "2.0.0-beta.2"
    assert document["map"]["profile"] == "medium-broad"
    assert [rule["signal_id"] for rule in rules] == EXPECTED_SIGNAL_IDS
    assert len({rule["id"] for rule in rules}) == 25

    all_form_ids: list[str] = []
    for rule in rules:
        signal_id = rule["signal_id"]
        assert rule["id"] == f"{signal_id}.medium-broad.v1"
        assert rule["match"] == "anyOf"
        assert rule["evidence_requirement"] == "positive_receipt"
        assert rule["decision"]
        assert rule["forms"]
        actual_form_ids = {form["id"] for form in rule["forms"]}
        assert actual_form_ids == EXPECTED_FORM_IDS[signal_id]
        assert all(form["description"] for form in rule["forms"])
        assert all(form_id.startswith(f"{signal_id}.") for form_id in actual_form_ids)
        all_form_ids.extend(actual_form_ids)

    assert len(all_form_ids) == len(set(all_form_ids))
    assert _signal_id_sha256([rule["signal_id"] for rule in rules]) == SIGNAL_ID_SHA256
    assert (
        document["fingerprints"]["evaluation_signal_id_sha256"]
        == SIGNAL_ID_SHA256
    )


def test_map_and_rubric_names_decisions_and_rule_references_are_identical():
    beta2_rows = {row["id"]: row for row in _rubric_rows(_load(BETA2_PATH))}
    map_rules = {
        rule["signal_id"]: rule for rule in _load(MAP_PATH)["map"]["rules"]
    }

    assert set(beta2_rows) == set(map_rules) == set(EXPECTED_SIGNAL_IDS)
    for signal_id in EXPECTED_SIGNAL_IDS:
        rubric_row = beta2_rows[signal_id]
        map_rule = map_rules[signal_id]
        assert rubric_row["name"] == map_rule["name"]
        assert rubric_row["decision"] == map_rule["decision"]
        assert rubric_row["interpretability_rule"] == map_rule["id"]


def test_terminal_states_and_positive_evidence_requirements_are_explicit():
    mapping = _load(MAP_PATH)["map"]
    terminal_states = mapping["terminal_states"]
    by_id = {state["id"]: state for state in terminal_states}

    assert list(by_id) == [
        "present",
        "absent",
        "source_missing",
        "not_evaluable",
        "unsupported",
        "failed",
    ]
    assert by_id["present"]["score_points"] == 4
    assert all(by_id[state]["score_points"] == 0 for state in by_id if state != "present")
    assert all(state["requirement"] for state in terminal_states)

    receipt = mapping["positive_evidence_receipt"]
    assert receipt["required"] == [
        "form_id",
        "source_uri",
        "locator",
        "observed_at",
        "mapping_version",
    ]
    assert receipt["optional"] == ["content_sha256"]
    assert receipt["mapping_version"] == "1.0.0"
    requirements = " ".join(receipt["requirements"])
    for field in receipt["required"] + receipt["optional"]:
        assert field in requirements


def test_beta1_contract_remains_byte_for_byte_immutable():
    beta1 = _load(BETA1_PATH)
    beta2 = _load(BETA2_PATH)

    assert _sha256(BETA1_PATH.read_bytes()) == BETA1_FILE_SHA256
    assert beta1["contract"]["version"] == "2.0.0-beta.1"
    assert (
        beta1["fingerprints"]["evaluation_signal_id_sha256"]
        == SIGNAL_ID_SHA256
    )
    assert (
        beta1["fingerprints"]["semantic_contract_sha256"]
        == BETA1_SEMANTIC_SHA256
    )
    assert _canonical_sha256(beta1["contract"]) == BETA1_SEMANTIC_SHA256
    assert beta2["fingerprints"]["semantic_contract_sha256"] != BETA1_SEMANTIC_SHA256
