# Changelog

All notable changes to `share-implementation` are documented here.

## [0.5.0] - 2026-07-15

### Added

- Added a provenance-preserving OpenAIRE Graph `10.6.0` native-evidence
  contract and deterministic adapter for S4, H2, H5, and A1-A4.
- Added exact COAR access, approved subject-scheme, contributor-PID, license,
  description, and embargo decision boundaries with bounded evidence receipts.
- Added an aggregate-only BigQuery pilot with exact frozen-ID validation,
  cumulative `$2.00` cost enforcement, deterministic jobs, checkpoint/resume,
  dead letters, and canonical receipts; the CLI exposes no full-export mode.
- Added positive, negative, malformed, near-miss, budget, checkpoint, and
  deterministic-output fixtures plus pinned SQL templates and pilot results.

### Changed

- Advanced the component producer version to `0.5.0`; the normalized snapshot
  scorer's version-bound identity is now
  `a237b3b5d76d709e009adbbcf0f845bff5f82f74687cf4ebbe43fb4643105ca7`.

### Validated

- Verified the frozen OpenAIRE `0.1.0` eligibility set contains exactly
  `73,442,068` unique IDs and the OpenAIRE `10.6.0` source contains exactly
  `86,236,354` unique IDs.
- Found `68,074,998` exact native matches (`92.692104%`) and `5,367,070`
  unmatched historical IDs (`7.307896%`). The coverage receipt is therefore
  blocked for a complete frozen-population export, as intended.
- Billed `105,194,192,896` bytes (`$0.597960` at `$6.25/TiB`) for validation
  and aggregate coverage; no native evidence rows were exported.

### Not included

- No namespace, DOI, fuzzy, case-folded, or inferred crosswalk is authorized.
- No relations query, relation-derived signal, production rescore, score
  release, tag, merge, or deployment is included.

## [0.4.0] - 2026-07-15

### Added

- Added a pinned OpenAIRE open-mapping registry with exactly 34 audited
  normalized license strings, their scheme labels, canonical IDs,
  permissive/restrictive classifications, and observed record counts.
- Added the audited exact `embargo` to `embargoed` access alias.
- Added public-path fixtures for every approved alias, near-miss fixtures for
  every registry scheme, and explicit governance/rights exclusion fixtures.

### Changed

- Advanced the normalized production adapter identity from `1.0.0` to
  `1.1.0`; its new semantic SHA-256 is
  `f9f2e23b6f98f5b782421756002fa3ecb8f3d9e3c7b2a40357d8ba4226f07604`.
- Scoped the new registry to OpenAIRE so the other ten repository adapter
  semantics remain unchanged and their existing score runs can be reused.
- Pinned every JSON contract to LF in Git so byte-level contract checks are
  reproducible on Windows and Linux.

### Not included

- PDM, RightsStatements.org In Copyright, HAL copyright, public-domain-mark,
  and other governance-decision values remain not evaluable.
- No production records or immutable score releases are changed by this
  component release.

## [0.3.0] - 2026-07-14

### Added

- Added canonical per-record score-result contract `1.0.0`, bundled JSON
  Schema, schema fingerprint verification, and runtime result validation.
- Added explicit `present`, `absent`, `unsupported`, `not_evaluable`,
  `source_missing`, and `failed` signal states with fixed-denominator scoring.
- Added strict structured decisions with normalized evidence receipts and a
  versioned record envelope.
- Added canonical outcome-field and count-alias normalization; outcomes remain
  report-only and never affect SHARE scores.
- Added a cross-repository golden fixture and equivalent result-contract tests.
- Added the pinned `normalized-production-snapshot` adapter contract and
  explicit policies for all 11 restored repository labels, including
  deterministic all-unsupported Figshare, OSF, and SRA fallbacks.
- Added a streaming `record-scores-csv-v1` shard runner with exact backend
  status codes, five terminal-state masks (including `source_missing_mask`),
  canonical score digests, durable checkpoints, dead letters, checksums, and
  reconciled manifests.
- Added bounded optional canonical evidence output and per-repository positive,
  negative, missing, and malformed fixtures.
- Added a bounded-memory raw `psql` row-to-JSON splitter with stable
  SHA-256-modulo partitioning, UTF-8 byte-order validation, exact-count refusal
  of truncated streams, source-manifest binding, durable atomic publication,
  and independent score-run partition verification.
- Added deterministic adapter and JSONL-to-CSV throughput benchmarks.
- Added a pinned cross-package pledge mapping receipt and parity tests for all
  45 policy-level `not_evaluable` decisions.
- Added a pinned 76,402,788-row source audit covering COPY-text transport risk,
  outcome/legacy numeric anomalies, and the 58 accepted negative age values.

### Changed

- Candidate results now emit the same producer, rubric, scoring, bucket,
  signal, evidence, and outcome semantics as `share-framework`.
- Candidate input now fails closed on unknown top-level and nested fields,
  malformed evidence, invalid counts, invalid states, and conflicting aliases.
- Preserved rubric `2.0.0-beta.1` byte-for-byte. The new production adapter is
  explicitly limited to evidence retained by the restored flattened schema;
  richer raw-repository adapters remain a separate boundary.
- Reconciled exact executable behavior and versioned rule IDs for access,
  placeholder descriptions, embargo state, GEO source-Type slots, NASA
  public-domain licensing, and OpenNeuro version DOIs. Ceilings remain based
  only on executable rules.
- Replaced unsafe direct COPY-text JSONL with psql unaligned/tuples-only
  `row_to_json(r)::text`, UTF-8 client encoding, and C-collated ID ordering;
  adapter and scorer identities now bind the exact transport contract.

## [0.2.0] - 2026-07-13

### Added

- Vendored the validated-candidate SHARE `2.0.0-beta.1` rubric manifest with its upstream receipts and fingerprints.
- Added an explicit opt-in scorer for caller-supplied tri-state decisions across the exact 25-signal beta contract.
- Added deterministic contract-parity fixtures and tests that require a fixed denominator of 25, four points per present signal, and exclusion of outcome metrics.

### Changed

- Labeled the existing inline repository scorer and validation artifacts as a legacy methodology prototype; their historical filenames and numerical outputs remain available.
- Removed the unpublished and unused `share-framework` package from runtime installation instructions.

### Not included

- No repository adapter was added or claimed.
- No production dataset was rescored.
- SHARE `2.0.0-beta.1` remains a non-live, non-adopted candidate.
