# Canonical SHARE 2.0 Result Contract Plan

**Plan version:** `1.0.0`
**Date:** 2026-07-14
**Target component version:** `0.3.0`
**Rubric contract:** `2.0.0-beta.1` (unchanged)

## Objective

Make the standalone candidate scorer emit and validate the same versioned
per-record result semantics as `share-framework`, without adding a runtime
dependency on an unpublished package.

## Required behavior

- Vendor the exact canonical result JSON Schema used by `share-framework`.
- Support the six terminal signal states: `present`, `absent`, `unsupported`,
  `not_evaluable`, `source_missing`, and `failed`.
- Award four points only for `present`; keep the denominator fixed at 25.
- Preserve boolean decision compatibility, map explicit `null` to
  `not_evaluable`, and map omitted signals to `source_missing`.
- Accept strict structured decisions with evidence receipts.
- Accept and normalize the five report-only outcome counts and documented
  aliases without allowing them to affect the score.
- Reject unknown fields, unknown nested fields, invalid states, invalid
  receipts, invalid outcome values, and conflicting aliases.
- Emit rubric, producer, score-math, bucket, signal, evidence, and outcome
  sections with the same field meanings as the framework scorer.

## Compatibility

- Keep `score_candidate_signals()` and the existing CLI entry point.
- Continue accepting the historical flat signal-decision JSON object.
- Permit a versioned envelope for record identity and unscored outcomes.
- Leave the legacy `rescore_unified.py` path untouched.
- Do not change, relabel, adopt, or activate rubric `2.0.0-beta.1`.

## Verification

- Check in the same semantic golden fixture as the framework repository.
- Run cross-repository-equivalent state, score, evidence, outcome, and strict
  validation cases.
- Run the complete implementation test suite.
- Confirm the vendored rubric hash remains unchanged.
- Bump component SemVer from `0.2.0` to `0.3.0` with changelog and documentation
  updates.

## Outcome

Implemented component `0.3.0` with result contract `1.0.0` while preserving
rubric `2.0.0-beta.1` byte-for-byte. Verification completed on 2026-07-14:

- 35 pytest cases passed;
- Ruff checks and formatting checks passed for all task-touched Python files;
- the JSON Schema passed Draft 2020-12 schema validation and validated a live
  scorer result;
- the cross-repository fixture produced normalized semantic-result SHA-256
  `1827c90ed51c03e592cbc62c291742d05f096af87e22e7a449e82fc9efdbf9db`;
- the result schema, result-contract module, and fixture are byte-identical to
  the framework copies;
- the rubric manifest remained at SHA-256
  `18a10ca798eacf502519933a08c68ab35457e301580b855471862816c47f638b`.
