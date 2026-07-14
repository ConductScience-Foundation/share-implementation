# Changelog

All notable changes to `share-implementation` are documented here.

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
