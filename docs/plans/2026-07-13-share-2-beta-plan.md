# SHARE 2.0 Beta Candidate Scoring Plan

**Date:** 2026-07-13
**Component release:** `share-implementation` `0.2.0`
**Rubric contract:** SHARE `2.0.0-beta.1`
**Evidence branch:** https://github.com/ShuhanCS/sharescore/tree/codex/share2-founding-validation
**Contract rendering:** newly authored canonical machine-readable rendering of the frozen evidence, with evidence receipt `f72f781610a340f0e8c8ef0b1002e25b96554a72`

## Objective

Add an explicit, opt-in scoring path for the validated-but-not-adopted SHARE 2.0 beta contract while preserving the existing scoring engine and historical outputs as a legacy prototype.

The candidate path will score caller-supplied signal decisions only. It will not claim that this repository can derive the 25 decisions from any repository's raw records.

## Required behavior

- Author and vendor the canonical machine-readable rendering of the frozen rubric evidence under `contracts/`, then pin its exact bytes.
- Enforce the exact 25-signal, five-bucket contract with five signals per bucket.
- Score each `True` decision as four points against a fixed denominator of 25.
- Treat `False` as absent and `None` as unsupported or not evaluable; neither shrinks the denominator.
- Reject outcome fields and unknown signal identifiers rather than allowing them into the candidate score.
- Return the rubric version, status, adoption/live flags, fingerprints, scoring constants, per-signal decisions, and per-bucket totals with every result.
- Keep candidate scoring opt-in and separate from `scoring/rescore_unified.py`.

## Compatibility and non-goals

- The current engine, validation scripts, and committed results remain available, but documentation and console labels will identify them as a legacy methodology prototype rather than the SHARE 2.0 candidate.
- No Zenodo, Dryad, OpenAIRE, OpenNeuro, SRA, ClinicalTrials.gov, GEO, NASA, EDI, Figshare, or Dataverse adapter will be invented in this change.
- No production dataset will be rescored.
- No adoption, live-deployment, or cross-repository predictive-validation claim will be made.
- The unpublished `share-framework` PyPI dependency will not be presented as an installation requirement for this standalone implementation.

## Verification

- Canonical-rendering SHA-256 integrity and semantic content parity with the frozen evidence.
- Manifest invariants: exact version, status, fingerprints, denominator, points, buckets, and signal IDs.
- Score boundaries: all present = 100, all absent/unsupported = 0, one present = 4.
- Tri-state behavior and fixed-denominator behavior.
- Unknown and outcome input rejection.
- Input immutability and deterministic JSON-compatible output.
- Legacy scorer remains importable and retains its existing result shape.
- Python syntax checks and the complete test suite pass without external datasets.

## Semantic version decision

This repository moves from an unversioned initial implementation to component version `0.2.0`: a new public candidate-scoring capability is additive, but the component is not yet stable. The rubric keeps its independent upstream version `2.0.0-beta.1`; this repository must not relabel it as stable `2.0.0` before formal adoption and live deployment.
