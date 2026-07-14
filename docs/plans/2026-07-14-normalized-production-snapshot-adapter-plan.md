# Normalized production snapshot adapter plan

**Status:** implemented and verified; production execution pending  
**Release:** `share-implementation` 0.3.0  
**Audience:** SHARE maintainers and production data operators

## Outcome

Add a deterministic, conservative adapter from the exact flattened ShareScore
`records` snapshot shape to the canonical SHARE 2.0 candidate result contract.
The adapter must be safe to run across the current production corpus without
turning missing raw metadata, importer defaults, or outcome metrics into score.

## Source boundary

- Pin a versioned JSON Schema for an export of the restored PostgreSQL
  `records` table. Only `id` and `repository` are universal identity fields;
  older importer artifacts without them are not eligible production inputs.
- Accept the same record objects as JSON Lines for fault-isolated bulk runs.
- Select one explicit repository policy per run: Zenodo, Dryad, OpenAIRE,
  SRA, ClinicalTrials.gov, GEO, NASA, EDI, OpenNeuro, Figshare, or OSF.
- Use `records.id` verbatim as both the backend record ID and canonical source
  record key. Require `records.repository` to match the run policy label. DOI,
  publication date, title, and keywords are nullable production metadata.
- Reject unknown repositories, unknown record fields, malformed field types,
  and missing record identity.
- Treat `views`, `download_count`, and `citation_count` only as reported,
  unscored outcomes. `influence`, `impulse`, and all legacy score columns are
  ignored.

## Evidence policy

- Begin every record with all 25 signals `unsupported`, then apply the frozen
  repository partition. Preserve all 45 pledge-level `not_evaluable` mappings
  instead of collapsing them back to unsupported.
- A repository policy may support a signal only where a retained normalized
  field still proves the rubric decision.
- A missing or null supported field becomes `source_missing`, not `absent`.
- An importer-default boolean `false` becomes `not_evaluable` unless the
  policy can prove that `false` represents an observed depositor choice.
- Recognized, explicit negative values may become `absent` (for example a
  restrictive known license or an explicit embargo).
- File-based signals remain unsupported without a retained native file list,
  except OpenNeuro R1 where the source-specific `has_README=true` flag is a
  frozen positive receipt. No other generic file flag proves R1-R5.
- Every terminal decision carries a canonical evidence or policy receipt.

## Policy ceilings

The initial support ceilings are fixed-denominator ceilings, not normalized
scores. Each supported signal can contribute four points:

| Repository | Supported signals | Ceiling |
| --- | --- | ---: |
| ClinicalTrials.gov | A1, E3 | 8 |
| Dryad | H5, A1-A4, E3 | 24 |
| EDI | H5, A1-A4 | 20 |
| Figshare | none in the flattened view | 0 |
| GEO | S4, H1, H5 | 12 |
| NASA | H5, A1-A4 | 20 |
| OpenAIRE | A1-A4 | 16 |
| OpenNeuro | A2, A3, R1, E4 | 16 |
| OSF | none in the flattened view | 0 |
| SRA | none in the flattened view | 0 |
| Zenodo | H5, A1-A4, E3 | 24 |

GEO `citation_count` is deliberately not used for E1. Even if an earlier
importer sometimes derived that value from a PubMed relationship, the frozen
field is an outcome count and no longer retains provenance proving a linked
publication.

The exact 76,402,788-row source audit found zero negative citation, view,
download, or impulse values; zero non-finite influence or legacy score floats;
and 58 negative ages. Age remains a valid signed integer and is never evidence
for a rule or a reason to reject a row.

## Deterministic identity

- Pin the source-schema, source-audit, and policy-manifest bytes by SHA-256.
- Pin a standalone mapping receipt for pledge content `2.0.0-beta.1`, including
  every supported/not-evaluable/unsupported partition, versioned rule ID, and
  pledge mapping digest.
- Build the adapter identity from the adapter SemVer, those artifact hashes, the
  rubric manifest hash, canonical result-schema hash, and the frozen detector
  asset reference used for the description/license decisions.
- Exclude run timestamps, paths, hostnames, and corpus counts from adapter
  identity.

## Streaming batch contract

- Process one record at a time; never retain the corpus in memory.
- Consume exact `psql -X -qAt` unaligned/tuples-only
  `row_to_json(r)::text` JSON Lines in UTF-8; direct COPY-text JSONL is unsafe
  because COPY doubles JSON backslashes.
- Require `ORDER BY r.id COLLATE "C" ASC` and compare exact UTF-8 ID bytes in
  the splitter so database locale cannot change the ordering contract.
- Split each globally byte-sorted repository stream with
  `sha256-record-id-mod-v1`, preserving ID order within every bounded shard.
  Bind manifest `1.0.1` to the canonical source-snapshot manifest URI/hash and
  require its exact repository count before publishing any final artifact.
- Run the pipeline under `set -o pipefail`; a truncated upstream psql stream
  also fails the split count gate even if EOF is otherwise syntactically valid.
- Emit one bounded score artifact per `--shard-index`/`--shard-count`
  invocation. A single 73-million-row OpenAIRE artifact is not approved.
- Write streaming `record-scores-csv-v1` rows in the exact backend field order,
  including terminal-state masks and the dedicated `source_missing_mask`.
- Canonical JSON Lines evidence output is optional and bounded for fixtures,
  canaries, and audits; it is not generated for a full 76-million-row run.
- Send malformed record units to a dead-letter JSON Lines file with record
  index, error class/message, and raw-unit SHA-256.
- Use the backend's deterministic score digest derived from run/shard identity,
  exact database record ID, terminal status, scores, masks, and evidence hash.
- Independently enforce each row's SHA-256-modulo shard membership during
  scoring; never trust filenames as partition evidence.
- Write periodic checkpoints with input fingerprint, next record index,
  counts, and safe output byte offsets. Resume truncates partial files to the
  last durable offsets before continuing.
- Publish final files atomically, then publish a reconciled manifest containing
  input/output checksums and the invariant
  `input_records = scored_rows + dead_letter_rows`.

## Verification

- Positive, explicit-negative, missing-evidence, and malformed fixtures for
  every repository policy.
- Contract tests for ceilings, outcomes staying unscored, source/policy hashes,
  deterministic adapter identity, canonical evidence receipts, and no generic
  file inference.
- Batch tests for JSONL and wrapped-record streaming, dead-letter behavior,
  checksums/reconciliation, idempotent row identity, and checkpoint resume.
- Splitter tests for fixed hash vectors, raw newline/tab/backslash/Unicode byte
  preservation, no headers/footers, C-collation ordering, deterministic bytes,
  exact count/hash reconciliation, truncated-stream refusal, and fail-closed
  input validation.
- Full test suite and lint of task files.
- A deterministic synthetic throughput benchmark that reports records/second,
  peak traced memory, bytes written, and corpus size.

## Verification result

Completed locally on 2026-07-14:

- 160 pytest cases passed across the complete implementation repository suite;
  all 16 standalone pledge-registry release tests passed.
- Ruff lint and format checks passed for all adapter, batch, splitter,
  benchmark, and task-test Python files.
- `git diff --check` passed.
- The finalized cross-repository result schema SHA-256 is
  `15511852313787f6015fecdcc2a009353d9ce4015cb794d3b631595367a78b3e`;
  normalized source schema SHA-256 is
  `59a0c98aea60bc819bc1e161a5ac6382b11fe208ae84b64ef2e80813796e98e6`;
  source audit SHA-256 is
  `f736cffe465f8f9a558b4cfde08ebee7b8bcc69c8617a446a7a547fa03452659`;
  normalized policy SHA-256 is
  `6c9f5ceb5c02bbf71b91ac888f902369265beaa420b014f06e4270ac9eaba2fa`;
  pledge mapping receipt SHA-256 is
  `5f5d759342b3b7d3b5a390aaabc3b714a84e077660961a558425b9f9dea246dc`;
  normalized adapter identity is
  `171f4dda4ff6127d4617cadb253833d39019a1b3868072a8449be23da50d8d85`;
  scorer identity is
  `cf187a59239fe974a69b4f30aeaf1d3ce82f0ac1746a68a691dad51921a17b62`.
- A 10,000-record deterministic benchmark measured 246.83 canonical API
  records/second and 2,838.29 complete JSONL-to-CSV records/second. The full
  path processed 4,840,000 input bytes into 1,670,295 CSV bytes in 3.52 seconds
  with 2,152,623 peak traced bytes.
- At that local full-path rate, four identical workers would process the
  current 76,402,788-record corpus in about 1.9 hours of scoring time. This is
  an extrapolation and excludes the guarded psql export, storage transfer, and
  backend load time.
