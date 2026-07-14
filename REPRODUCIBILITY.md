# Reproducing SHARE Implementation Results

This repository contains two reproducibility paths with different meanings:

1. the opt-in SHARE `2.0.0-beta.1` candidate aggregator, which is deterministic and works from explicit signal decisions; and
2. the historical methodology prototype, which depends on external repository snapshots and inline mappings.

The candidate is validated but not adopted and not live. Reproducing it does not reproduce the current public score at https://sharescore.org/.

## Prerequisites

- Python 3.9 or later
- the dependencies in `requirements-dev.txt`

```bash
python -m pip install -r requirements-dev.txt
```

The repository does not install `share-framework` from PyPI. The framework specification is maintained at https://github.com/ConductScience-Foundation/share-framework.

## Candidate contract integrity

The exact input contract is vendored at `contracts/share-rubric-2.0.0-beta.1.json`. This file is the newly authored canonical machine-readable rendering of the frozen SHARE 2 candidate contract and validation evidence. It is not a copy of a manifest that existed at the evidence commit.

The frozen evidence and receipts are maintained on this source branch:

https://github.com/ShuhanCS/sharescore/tree/codex/share2-founding-validation

The `candidate_head` recorded in the manifest identifies the frozen evidence state used to author the rendering; it is not the Git origin of a pre-existing manifest blob.

The vendored file's SHA-256 is:

```text
18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b
```

The manifest also pins two contract-level fingerprints:

```text
evaluation_signal_id_sha256 = 2d71498895ccafbca8bcb80122f165222f9b7baa4809a41cf0903d099a29e012
semantic_contract_sha256     = f0560741d2014d541a6a5f322985613e92b5c997d4128145f64c7b915e9438a8
```

On PowerShell, verify the vendored file bytes with:

```powershell
(Get-FileHash contracts/share-rubric-2.0.0-beta.1.json -Algorithm SHA256).Hash.ToLowerInvariant()
```

The candidate scorer fails closed if the pinned version, status, 25 signal IDs, denominator, points, outcomes, or contract state move unexpectedly.

## Reproduce candidate aggregation

Prepare a JSON object mapping candidate signal IDs to `true`, `false`, or `null`. Missing keys and `null` both mean unsupported or not evaluable.

```json
{
  "S1": true,
  "S2": false,
  "R1": true,
  "R2": null,
  "E3": true
}
```

Run the opt-in scorer:

```bash
python -m scoring.share2_candidate decisions.json
```

The result uses a fixed denominator of 25 and awards four points per present signal. For the example above, the score is 12.0. Unsupported signals never shrink the denominator. Outcome measures such as views, downloads, citations, derivatives, and mentions are not accepted as score inputs.

This step reproduces aggregation only. It does not infer the 25 decisions from a repository record and does not certify an adapter.

## Run parity and regression checks

```bash
python -m pytest -q
```

The offline suite verifies:

- byte parity with the pinned manifest;
- the exact signal identifiers and fixed `/25` arithmetic;
- all-present, all-absent, all-unsupported, and mixed tri-state fixtures;
- rejection of outcomes, detector IDs, unknown keys, and non-boolean values;
- deterministic output and contract-drift refusal; and
- preservation of the historical scorer's return shape.

## Historical methodology prototype

The following workflow reproduces historical development artifacts, not the SHARE 2.0 beta candidate. Its raw databases are intentionally not committed.

Set the directory containing those legacy DuckDB and JSON snapshots:

```bash
export SHARE_DATA_DIR=/path/to/share-implementation/data
```

Then run:

```bash
python scoring/rescore_unified.py
python validation/validate_v2.py
python validation/consistency_validation.py
```

See `data/README.md` for the expected historical inputs. The prototype contains inline mappings for seven repositories; it does not load mappings from https://github.com/ConductScience-Foundation/share-pledges and it does not implement the candidate's repository adapters.

Historical filenames such as `unified_scores_v2.json` and `results/validation_v2.json` are preserved for reference. The generic `v2` in those filenames is legacy naming and must not be read as SHARE `2.0.0-beta.1` parity.

## Reproducibility boundary

A full repository rescore requires separately versioned adapters, source snapshots, provenance receipts, and adapter-level parity fixtures. Those artifacts are not claimed by component version `0.2.0`. Until they exist, candidate inputs must be explicit, independently measured signal decisions.
