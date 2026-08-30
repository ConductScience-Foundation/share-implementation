# Changelog

All notable changes to `share-implementation` are documented here.

## [0.7.0] - 2026-08-30

### Added

- Added the `ccdi-data-catalog-public-metadata-v1` adapter for a complete,
  frozen 450-record CCDI Data Catalog snapshot.
- Added deterministic collection records, evidence receipts, score summaries,
  source checksums, and release receipts under SHARE `2.0.0-beta.2`.
- Added one focused test for score math, evidence states, complete-population
  enforcement, and the first recommendation rule.

### Scoring boundary

- The collection supports `S4`, `H1`, `H5`, `E1`, and `E3`, for a fixed
  denominator ceiling of 20 out of 100.
- Access, consent, license, file, code, and version evidence remains
  unsupported unless a later authoritative source supplies it.
- This release does not change the existing 76,402,788-record global score
  release or its 11 repository policies.
- The historical candidate and normalized-production scorers retain their
  frozen `0.6.0` producer identity when the package version advances.

## [0.6.0] - 2026-07-17

### Added

- Adopted the versioned SHARE 1-style interpretability plan for the
  `2.0.0-beta.2` rubric and `0.4.0` score release: repository-native equivalent
  evidence forms, explicit terminal-state semantics, and verifiable evidence
  pointers across all 25 signals.
- Added the audited Figshare production subset mapping: 21 supported signals,
  including R1-R5, for 62 harvested records plus one explicit source-missing
  record in the unchanged 76,402,788-record universe.

### Changed

- Reserved rich policy contract `2.0.0` for the one-time compatibility-plus-R
  baseline while preserving the published `0.3.0` / `2.0.0-beta.1` identities.

## [0.5.0] - 2026-07-16

### Added

- Integrated the complete Tier-1 native scoring history for all 11 production
  repositories, including repository-specific state builders, deterministic
  sharded emission, composition, and independent artifact validation.
- Added frozen rich re-harvest source-schema, scoring-policy, and source-audit
  contracts for ShareScore score release `0.3.0`.
- Added contract-parity tests for the exact 76,402,788-record production
  universe, all repository support partitions and ceilings, native-key audit
  roots, final terminal counts, and machine-portable contract content.

### Changed

- Classified the 1,378 exact production native keys absent from their frozen
  rich harvests as record-level unsupported tombstones: score zero, status 2,
  and all signal masks zero. They are not fabricated scores, failed attempts,
  or not-evaluable records.
- Frozen final release coverage at 76,401,346 scored and 1,442 unsupported
  records, including the 64 repository-level unsupported Figshare and OSF
  records; `not_evaluable=0` and `failed=0`.
- Required OpenNeuro output to join by its dataset accession while retaining
  the exact production DOI as `source_record_key`.
- Preserved every `0.4.0` normalized-production and OpenAIRE exact-mapping
  behavior while adding the separate rich/native path.
- Advanced the deterministic normalized scorer identity to component version
  `0.5.0`; its semantic SHA-256 is
  `a237b3b5d76d709e009adbbcf0f845bff5f82f74687cf4ebbe43fb4643105ca7`.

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
