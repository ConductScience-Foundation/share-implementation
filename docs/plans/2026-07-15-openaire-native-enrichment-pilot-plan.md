# OpenAIRE native-evidence pilot plan

Version: `0.2.0`

Status: completed with exact-match blocker

## Goal

Add a deterministic OpenAIRE Graph `10.6.0` native-evidence boundary without
changing the released normalized-snapshot adapter. The pilot proves the source
schema, exact frozen-eligibility join, evidence receipts, cost guard, and
checkpoint/resume path before any full native export or production rescore.

The component target is `share-implementation` `0.5.0`, a backward-compatible
feature release based on `v0.4.0`. This branch will not be tagged, merged, or
deployed by the pilot.

## Pinned source

- BigQuery dataset: `openaire-graph.oag_v10_6_0`, location `EU`
- Research-data table: `openaire-graph.oag_v10_6_0.datasets`
- OpenAIRE model documentation:
  `https://graph.openaire.eu/docs/10.6.0/data-model/entities/research-product/`
- OpenAIRE cloud-access documentation:
  `https://graph.openaire.eu/docs/cloud-access/`
- Frozen ShareScore eligibility release: score release `0.1.0`
- Frozen OpenAIRE eligibility count: exactly `73,442,068` unique source IDs

The source table currently reports `86,236,354` rows. Its all-current contents
are never a substitute for the frozen eligibility population.

## Non-negotiable invariants

1. Every extracted row is admitted by an inner join to a caller-supplied,
   release-bound frozen-ID staging table. The staging contract requires exactly
   `73,442,068` non-empty, unique IDs and a pinned SHA-256 manifest receipt.
2. Joining is exact UTF-8 string equality. No DOI, namespace, case, prefix,
   substring, fuzzy, or inferred identifier matching is allowed.
3. Duplicate native source IDs, duplicate frozen IDs, count drift, unmatched
   frozen IDs, or output cardinality drift fail closed and are reported.
4. Access is read only from `bestAccessRight` or instance `accessRight` values
   carrying the declared COAR scheme. Openness is never inferred from an ID
   namespace, repository, URL, source, `isGreen`, or `openAccessColor`.
5. License decisions use only explicit instance license strings and the pinned
   exact license registry. Rights statements and public-domain marks remain
   governance decisions unless separately approved.
6. Embargo decisions use `embargoEndDate`; `publicationDate` and
   `dateOfCollection` must never be treated as embargo or collection-period
   evidence. Extraction time is supplied explicitly and included in receipts.
7. H5 uses the same substantive-description rules as the existing adapter, but
   evaluates the native `descriptions` array. Empty, malformed, and placeholder
   values do not pass.
8. Subject evidence is eligible for S4 only when both scheme and value are
   present. Free-text or missing-scheme subjects never prove controlled
   classification.
9. Contributor PID evidence is eligible for H2 only when the author PID has an
   explicit approved person-ID scheme and a non-empty value. Resource PIDs do
   not prove contributor identity. Organization PID/H3 is deferred because it
   requires relations.
10. The pilot reads only the `datasets` table. The multi-terabyte `relations`
    table and all relation-derived H3/E1/E2/E3/E4 signals are out of scope.

## Pilot signals

| Signal | Native field | Pilot decision boundary |
| --- | --- | --- |
| A1 | `bestAccessRight`, `instances[*].accessRight` | Declared COAR access code/label only |
| A2 | `instances[*].license` | Exact recognized license string only |
| A3 | `instances[*].license` | Exact recognized open-data license only |
| A4 | `bestAccessRight`, `embargoEndDate` | No active embargo at pinned evaluation time |
| H5 | `descriptions[*]` | At least one substantive native description |
| S4 | `subjects[*].subject` | Non-empty value plus explicit approved controlled scheme |
| H2 | `authors[*].pid.id` | Non-empty PID plus explicit approved person-ID scheme |

All other signals are emitted as `unsupported` by this pilot adapter. A native
field being populated is not itself evidence that a rubric signal passes.

## Canonical outputs

The extractor emits UTF-8 JSON Lines in frozen-ID byte order. Each row contains:

- frozen source ID and native OpenAIRE ID;
- source dataset/table/version and source row fingerprint;
- adapter name/version/fingerprint and query fingerprint;
- extraction/evaluation timestamp supplied by the run manifest;
- one canonical state and bounded evidence receipt for every pilot signal;
- raw evidence references limited to field path, scheme, normalized value,
  provenance/trust when present, and deterministic evidence hash;
- no unbounded description or JSON payload in the score output.

A run receipt records the frozen manifest digest, query digest, BigQuery job ID,
bytes processed/billed, source and output counts, unmatched and duplicate
counts, chunk/checkpoint ledger, output checksum, and terminal status.

## Cost and execution guard

- Every query is dry-run first in `EU`.
- Default maximum bytes billed is `200,000,000,000` bytes.
- The CLI computes an estimated cost with a configurable per-TiB rate and
  refuses work whose dry run or requested maximum exceeds a hard `$2.00` cap.
- Pilot coverage queries aggregate counts only; no full `73,442,068`-row native
  evidence export is authorized in this branch.
- Query text is rendered only from validated BigQuery identifiers and bound
  scalar parameters. User-supplied SQL fragments are forbidden.

## Checkpoint and recovery

The run is split into idempotent stages: validate frozen table, dry run, execute
coverage, validate coverage, and publish receipt. Each completed stage is
atomically checkpointed with its input fingerprints. `--resume` accepts only a
checkpoint whose source, frozen manifest, query, adapter, and run IDs match.
Failures write a bounded dead-letter receipt; partial output is never promoted.

## Implementation sequence

1. Pin a native source/output contract and coverage-query templates.
2. Implement JSON parsing and fail-closed native evidence decisions.
3. Implement frozen-table validation, query rendering, dry-run/cost refusal,
   checkpoint/resume, coverage validation, and run receipts.
4. Add positive, negative, malformed, scheme-near-miss, duplicate-ID, cost-cap,
   checkpoint, and deterministic-output fixtures and tests.
5. Run a schema sample and aggregate-only coverage pilot under the `$2` cap.
6. Update reproducibility docs, changelog, and component version to `0.5.0`.
7. Commit and push only this feature branch. Do not tag, merge, deploy, or start
   a full export.

## Exit criteria

- The complete offline test suite passes.
- Re-running fixtures produces byte-identical evidence and receipts apart from
  explicitly supplied run/job values.
- A real BigQuery dry run and bounded pilot query prove the v10.6.0 JSON paths.
- Reported coverage distinguishes exact frozen-population results from any
  exploratory all-current-table observations.
- Unsupported and deferred signals are enumerated, not silently omitted.

## Pilot result

The bounded pilot completed on 2026-07-15. It did not run a full native export
and did not modify production or score release `0.2`.

- Frozen eligibility validation: `73,442,068` rows, `73,442,068` distinct,
  zero blank IDs, and zero non-ASCII IDs.
- Native source validation: `86,236,354` rows, `86,236,354` distinct, and zero
  blank IDs.
- Exact matches: `68,074,998` (`92.692104%`).
- Unmatched frozen IDs: `5,367,070` (`7.307896%`).
- Core validation and coverage billing: `105,194,192,896` bytes,
  `$0.597960` at `$6.25/TiB`.
- Exact unmatched-namespace diagnostic: `7,665,090,560` billed bytes,
  `$0.043571`.
- All known pilot, diagnostic, and schema-exploration query billing for this
  work: `116,742,160,384` bytes, approximately `$0.663602`; this remains below
  the `$2.00` task ceiling.

Aggregate candidate coverage among the exact-match population is:

| Native evidence candidate | Records |
| --- | ---: |
| COAR access | 41,017,030 |
| Explicit license | 47,086,725 |
| Recognized exact license | 47,026,869 |
| Substantive description | 21,791,776 |
| Explicit FOS/SDG subject | 2,580,092 |
| Explicit approved contributor PID | 194,719 |
| `embargoEndDate` | 1,824,095 |

All five checked JSON fields had zero malformed-type observations. Candidate
counts are coverage indicators; the per-record adapter remains authoritative
for actual signal decisions.

The receipt is intentionally `blocked` for a complete frozen-population
export. The two largest unmatched namespaces, `doi_dedup___` and
`doi_________`, account for `3,655,559` IDs (`68.110887%` of unmatched IDs).
This supports a source-version/crosswalk investigation but does not justify an
automatic alias. Native extraction is safe only for the `68,074,998` exact
matches unless a separately reviewed crosswalk is adopted.
