from __future__ import annotations

import pytest

from scoring.tier1_score_r import (
    INTERPRETABILITY_MAP_VERSION,
    R_RULE_REGISTRY,
    R_RULESET_VERSION,
    evaluate_r,
    score_r,
)


EXPECTED_FORMS = {
    "R1": (
        "R1.readme",
        "R1.documentation-file",
        "R1.docs-folder",
        "R1.data-dictionary",
        "R1.codebook",
        "R1.user-guide",
        "R1.protocol-file",
        "R1.project-wiki",
    ),
    "R2": ("R2.code-file", "R2.code-folder", "R2.linked-code-repository"),
    "R3": (
        "R3.requirements-file",
        "R3.environment-file",
        "R3.container-file",
        "R3.package-manifest",
        "R3.python-project",
        "R3.declared-manifest",
    ),
    "R4": ("R4.individual-file-list", "R4.archive-member-listing"),
    "R5": ("R5.meaningful-filename",),
}


def test_registry_is_local_versioned_and_uses_frozen_medium_broad_ids():
    assert INTERPRETABILITY_MAP_VERSION == "1.0.0"
    assert R_RULESET_VERSION == "1.0.0"
    assert tuple(R_RULE_REGISTRY) == ("R1", "R2", "R3", "R4", "R5")
    for signal_id, rule in R_RULE_REGISTRY.items():
        assert rule == {
            "rule_id": f"{signal_id}.medium-broad.v1",
            "mapping_version": "1.0.0",
            "ruleset_version": "1.0.0",
            "match": "anyOf",
            "forms": EXPECTED_FORMS[signal_id],
        }


def test_unavailable_and_observed_empty_sources_have_distinct_states():
    missing = evaluate_r(None)
    empty = evaluate_r([])

    assert [row["state"] for row in missing.values()] == ["source_missing"] * 5
    assert [row["state"] for row in empty.values()] == ["absent"] * 5
    assert all(row["form_id"] is None for row in missing.values())
    assert all(row["evidence_locators"] == [] for row in empty.values())
    assert score_r(None) == {signal_id: None for signal_id in EXPECTED_FORMS}
    assert score_r([]) == {signal_id: False for signal_id in EXPECTED_FORMS}


def test_envelope_none_empty_and_partial_semantics_do_not_invent_absence():
    assert evaluate_r({"files": None})["R1"]["state"] == "source_missing"
    assert evaluate_r({"files": []})["R1"]["state"] == "absent"

    partial = evaluate_r(["README.md"], source_observed=False)
    assert partial["R1"]["state"] == "present"
    assert partial["R2"]["state"] == "source_missing"
    assert partial["R4"]["state"] == "present"


@pytest.mark.parametrize(
    ("evidence", "kwargs", "form_id", "locator"),
    [
        (["README.md"], {}, "R1.readme", "README.md"),
        (["documentation.pdf"], {}, "R1.documentation-file", "documentation.pdf"),
        (["docs/"], {}, "R1.docs-folder", "docs/"),
        (["metadata/data_dictionary.csv"], {}, "R1.data-dictionary", "metadata/data_dictionary.csv"),
        (["codebook.pdf"], {}, "R1.codebook", "codebook.pdf"),
        (["user-guide.html"], {}, "R1.user-guide", "user-guide.html"),
        (["study_protocol.txt"], {}, "R1.protocol-file", "study_protocol.txt"),
        (None, {"source_observed": True, "wiki_pointers": ["https://osf.io/abcd/wiki/"]}, "R1.project-wiki", "https://osf.io/abcd/wiki/"),
    ],
)
def test_r1_accepts_each_approved_documentation_form(evidence, kwargs, form_id, locator):
    result = evaluate_r(evidence, **kwargs)["R1"]
    assert result["state"] == "present"
    assert result["form_id"] == form_id
    assert result["evidence_locators"] == [locator]


@pytest.mark.parametrize(
    ("evidence", "kwargs", "form_id", "locator"),
    [
        (["analysis.R"], {}, "R2.code-file", "analysis.R"),
        (["scripts/"], {}, "R2.code-folder", "scripts/"),
        (None, {"source_observed": True, "linked_code_repositories": ["https://github.com/example/analysis"]}, "R2.linked-code-repository", "https://github.com/example/analysis"),
    ],
)
def test_r2_accepts_code_files_folders_and_linked_repositories(evidence, kwargs, form_id, locator):
    result = evaluate_r(evidence, **kwargs)["R2"]
    assert result["state"] == "present"
    assert result["form_id"] == form_id
    assert result["evidence_locators"] == [locator]


@pytest.mark.parametrize(
    ("evidence", "kwargs", "form_id"),
    [
        (["requirements.txt"], {}, "R3.requirements-file"),
        (["environment.yml"], {}, "R3.environment-file"),
        (["Dockerfile"], {}, "R3.container-file"),
        (["package.json"], {}, "R3.package-manifest"),
        (["pyproject.toml"], {}, "R3.python-project"),
        (None, {"source_observed": True, "declared_manifests": ["$.metadata.software.manifest"]}, "R3.declared-manifest"),
    ],
)
def test_r3_accepts_environment_package_and_declared_manifests(evidence, kwargs, form_id):
    result = evaluate_r(evidence, **kwargs)["R3"]
    assert result["state"] == "present"
    assert result["form_id"] == form_id
    assert result["evidence_locators"]


def test_r3_rejects_an_undeclared_generic_repository_manifest():
    result = evaluate_r(["manifest.json"])["R3"]
    assert result["state"] == "absent"
    assert result["form_id"] is None
    assert result["evidence_locators"] == []


def test_r4_rejects_opaque_blob_but_accepts_visible_archive_members():
    opaque = evaluate_r(["deposit.zip"])
    assert opaque["R4"] == {
        "rule_id": "R4.medium-broad.v1",
        "state": "absent",
        "form_id": None,
        "evidence_locators": [],
    }

    visible = evaluate_r(
        {
            "files": ["deposit.zip"],
            "archive_members": {"deposit.zip": ["data/observations.csv", "src/analysis.py"]},
        }
    )
    assert visible["R4"] == {
        "rule_id": "R4.medium-broad.v1",
        "state": "present",
        "form_id": "R4.archive-member-listing",
        "evidence_locators": [
            "deposit.zip!/data/observations.csv",
            "deposit.zip!/src/analysis.py",
        ],
    }
    assert visible["R2"]["form_id"] == "R2.code-file"
    assert visible["R2"]["evidence_locators"] == ["deposit.zip!/src/analysis.py"]


def test_r4_treats_individual_and_transparently_compressed_files_as_listed():
    assert evaluate_r(["observations.csv"])["R4"]["form_id"] == "R4.individual-file-list"
    assert evaluate_r(["observations.csv.gz"])["R4"]["form_id"] == "R4.individual-file-list"
    assert evaluate_r(["archive.tar.gz"])["R4"]["state"] == "absent"


@pytest.mark.parametrize(
    "filename",
    [
        "file_2.dat",
        "1234.csv",
        "5d41402abc4b2a76b9719d911017c592.csv",
        "550e8400-e29b-41d4-a716-446655440000.tsv",
        "GSE123456.txt",
        "NCT01234567.csv",
        "PRJNA123456.tsv",
        "E-MTAB-1234.zip",
    ],
)
def test_r5_rejects_generic_hash_uuid_and_accession_only_names(filename):
    assert evaluate_r([filename])["R5"] == {
        "rule_id": "R5.medium-broad.v1",
        "state": "absent",
        "form_id": None,
        "evidence_locators": [],
    }


def test_r5_accepts_a_human_readable_descriptive_filename():
    result = evaluate_r(["GSE123456.txt", "subject_demographics.csv"])["R5"]
    assert result["state"] == "present"
    assert result["form_id"] == "R5.meaningful-filename"
    assert result["evidence_locators"] == ["subject_demographics.csv"]


def test_results_are_deterministic_deduplicated_and_use_explicit_locators():
    first = evaluate_r(
        [
            {"name": "README.md", "locator": "$.files[2]"},
            {"name": "README.md", "locator": "$.files[1]"},
            {"name": "README.md", "locator": "$.files[1]"},
        ]
    )
    second = evaluate_r(
        [
            {"name": "README.md", "locator": "$.files[1]"},
            {"name": "README.md", "locator": "$.files[2]"},
        ]
    )
    assert first == second
    assert first["R1"]["evidence_locators"] == ["$.files[1]", "$.files[2]"]


def test_unknown_envelope_fields_and_invalid_source_state_fail_closed():
    with pytest.raises(ValueError, match="unknown R evidence"):
        evaluate_r({"files": [], "invented": True})
    with pytest.raises(TypeError, match="source_observed"):
        evaluate_r({"files": [], "source_observed": "yes"})
