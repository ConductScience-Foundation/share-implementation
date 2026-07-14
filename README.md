# SHARE Implementation

Reference scoring code and reproducibility artifacts for the SHARE framework.

- Component version: `0.2.0`
- Candidate rubric: `2.0.0-beta.1`
- Candidate status: validated candidate, not adopted, not live

This repository now keeps two paths deliberately separate:

1. `scoring/share2_candidate.py` is the opt-in aggregator for the exact SHARE `2.0.0-beta.1` contract. It scores caller-supplied tri-state signal decisions and does not claim to derive them from repository records.
2. `scoring/rescore_unified.py` is the historical inline-mapping prototype. Its filenames and numerical artifacts are preserved for reproducibility, but it is not the SHARE 2.0 candidate scorer.

## Repository ecosystem

| Repository | Purpose | URL |
|---|---|---|
| `sharescore` | Candidate contract, validation evidence, and website | https://github.com/ShuhanCS/sharescore |
| `share-framework` | Framework specification | https://github.com/ConductScience-Foundation/share-framework |
| `share-pledges` | Repository signal mappings | https://github.com/ConductScience-Foundation/share-pledges |
| `share-implementation` | Candidate aggregation plus legacy scoring and validation artifacts | https://github.com/ConductScience-Foundation/share-implementation |

The unpublished `share-framework` name is not a PyPI runtime dependency of this repository.

## Install

Python 3.9 or later is required.

```bash
python -m pip install -r requirements.txt
```

For tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Score explicit SHARE 2.0 beta decisions

Create a JSON object whose keys are candidate signal IDs and whose values are:

- `true`: present, four points;
- `false`: evaluable but absent, zero points;
- `null` or an omitted key: unsupported or not evaluable, zero points.

Example `decisions.json`:

```json
{
  "S1": true,
  "S2": false,
  "R1": true,
  "R2": null,
  "E3": true
}
```

Score it explicitly:

```bash
python -m scoring.share2_candidate decisions.json
```

Or call the Python API:

```python
from scoring.share2_candidate import score_candidate_signals

result = score_candidate_signals({
    "S1": True,
    "S2": False,
    "R1": True,
    "R2": None,
    "E3": True,
})

print(result["share_score"])       # 12.0
print(result["rubric_version"])    # 2.0.0-beta.1
print(result["rubric_status"])     # validated_candidate
```

The scorer accepts only the 25 manifest signal IDs. Views, downloads, citations, derivatives, mentions, detector IDs such as `Rc1`, and other unknown fields are rejected. The scorer does not inspect raw records and does not include repository adapters.

## Candidate scoring contract

SHARE `2.0.0-beta.1` has 25 binary signals across five buckets. Every present signal contributes four points.

```text
SHARE = 4 × signals present
      = 100 × signals present / 25
```

| Bucket | Name | Signals | Maximum |
|---|---|---:|---:|
| S | Stewardship | 5 | 20 |
| H | Harmonization | 5 | 20 |
| A | Access | 5 | 20 |
| R | Reusability | 5 | 20 |
| E | Engagement | 5 | 20 |

Unsupported and non-evaluable signals score zero without shrinking the denominator. Outcome metrics remain reportable but unscored.

The vendored contract is the canonical machine-readable rendering of the frozen candidate evidence at `contracts/share-rubric-2.0.0-beta.1.json`. It includes:

- evaluation signal fingerprint `2d71498895ccafbca8bcb80122f165222f9b7baa4809a41cf0903d099a29e012`;
- semantic contract fingerprint `f0560741d2014d541a6a5f322985613e92b5c997d4128145f64c7b915e9438a8`;
- frozen-evidence commit and validation receipts;
- explicit `adopted: false` and `live: false` state.

Upstream source branch: https://github.com/ShuhanCS/sharescore/tree/codex/share2-founding-validation

## Repository adapters

This release does not add or certify a repository adapter. A repository adapter must measure the exact 25 decisions from repository-native evidence and pass its own provenance and parity checks before its output can be scored here.

In particular, the five Reusability decisions require depositor-visible file manifests. The flattened databases used by the legacy prototype do not retain enough raw file information to establish those decisions.

## Legacy methodology prototype

The historical engine remains available for reproducing earlier development artifacts:

```bash
export SHARE_DATA_DIR=/path/to/legacy/data

python scoring/rescore_unified.py
python scoring/rescore_unified.py zenodo
python scoring/rescore_unified.py --fillrates
python validation/validate_v2.py
python validation/consistency_validation.py
```

These commands require external databases that are not committed to this repository. The engine contains inline mappings for Zenodo, Dryad, OpenAIRE, OpenNeuro, SRA, ClinicalTrials.gov, and GEO. It does not automatically consume `share-pledges`, and it does not implement the SHARE 2.0 candidate adapters.

Historical filenames such as `unified_scores_v2.json` and `results/validation_v2.json` are retained to avoid breaking references. Their metadata and documentation identify them as legacy prototype artifacts.

## Live platform boundary

The public API continues to describe the live rubric, not this non-adopted candidate. Do not compare candidate results with live scores as if they were the same version.

- Live platform: https://sharescore.org/
- API documentation: https://api.sharescore.org/docs

## Structure

```text
contracts/
  share-rubric-2.0.0-beta.1.json  # Exact upstream candidate contract
scoring/
  share2_candidate.py             # Opt-in tri-state candidate aggregation
  rescore_unified.py              # Historical inline-mapping prototype
tests/
  fixtures/                       # Contract-parity cases
  test_share2_candidate.py        # Offline candidate and legacy checks
validation/
  validate_v2.py                  # Historical prototype validation
  consistency_validation.py       # Historical consistency analysis
results/
  validation_v2.json              # Historical pre-computed output
data/
  README.md                       # External legacy data inventory
```

## Reproducibility

See `REPRODUCIBILITY.md` for contract-integrity checks, candidate scoring, tests, and the separate legacy-data workflow.

## License

Apache 2.0.

## Citation

He S, He YH, Corscadden L. SHARE Framework: A Universal Data Sharing Quality Score. ConductScience Foundation, 2026. https://sharescore.org/
