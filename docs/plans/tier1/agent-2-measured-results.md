# Agent 2 — measured Tier-1 rescore (OpenAIRE + Zenodo, the 98%)

**Date:** 2026-07-15. Measured from the rich DuckDB snapshots under frozen rubric
`2.0.0-beta.1` (25 signals x 4 pts, denom 25). Read-only measurement, not yet the
production `record-scores-csv-v1` artifact.

## Headline

| Repo | records | 0.1.0 supported signals | Tier-1 supported | 0.1.0 scored | Tier-1 scored (lower bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenAIRE | 73,443,566 | 4 (A1–A4) | 10 | 14,231,797 (19.4%) | **49,565,462 (67.5%)** |
| Zenodo | 1,328,100 | 6 | 11 (+R pending) | — | **1,328,100 (100%)** |
| **Combined** | 74,771,666 | | | ~14.9M | **50,893,562 (68.1%)** |

**Lower bound recovers ~36M records** from `not_evaluable` to `scored` — measured,
not projected. This is the conservative floor.

## The bound, stated honestly

- **Lower bound (67.5% OpenAIRE):** a record counts as scored only when it shows
  at least one POSITIVE signal (positive evidence observed). Treats every
  presence-boolean `false` as `source_missing`.
- **Upper bound (~100%):** if Agent 6 confirms the `has_*` booleans are *observed
  presence* (a `false` means the importer looked and the depositor supplied
  nothing = evaluable-absent), then nearly every record is scored. OpenAIRE's
  `has_language` is true on 100% of rows, which is direct evidence the importer
  visited every record — supporting the upper bound.
- The truth is between; **Agent 6's provenance audit resolves it.** Until then we
  publish the lower bound and never claim the upper.

## Scores are honest, not high

Mean scored SHARE: OpenAIRE 12.7/100, Zenodo 20.0/100. These are deliberately low
— the 25-signal rubric is strict and aggregator records are genuinely sparse. The
Tier-1 win is **evaluability** (a defensible, evidenced zero) not score inflation.
A low score now means "documented poorly," not "we couldn't look."

## Per-repo mapping (ad-hoc snapshot schema -> signals)

**OpenAIRE** supported: S1 has_geoLocations, S3 has_contributors, S4 has_subjects
(PENDING Agent 6), H5 has_descriptions, A1/A4 best_access_right_label, A2/A3
license (raw), A5 formats, E4 has_version. Unsupported (dropped on import):
H2 ORCID, H3 ROR, H4, E1/E2/E3 relations+grants, E5, R1–R5, S2 (pub_date only),
S5. Access is NULL on 91.5% -> those are source_missing, not absent.

**Zenodo** supported: S1 locations, S2 dates, S3 contributors, S4 subjects, H1
method, H4 reference, H5 description, A1 access_right (98% open), A2/A3 license_id
(SPDX; 'notspecified'=absent), A4 no-embargo, E2 related_identifiers, E3 grants,
E4 version. R1–R5 pending Agent 5 `zenodo.files.db` (multi-week pull). Rich JSONL
sample with files gave 24/25 evaluable in the earlier pilot.

## Receipts written (consolidation glue)

`registry/openaire.source.json`, `registry/zenodo.source.json` (schema per the
contract; `sha256: pending-compose` — 13 GB hashes computed at compose to avoid
disk contention with running harvesters).

## Parallel status observed at write time

Peer agents are already dropping conformant outputs into the shared folder:
`nasa.source.json` (Agent 3; S1,S4,H5,A1,A2,A3,A5 + R1–R5 via files, 36,033 rows),
`openneuro.source.json` (Agent 4; 11 signals, 1,818 rows), and Agent 5 file
sidecars `dryad.files.db` / `openneuro.files.db` / `zenodo.files.db` actively
writing. The consolidation contract works end-to-end.

## Next (Agent 2)

1. Formalize the OpenAIRE/Zenodo translation into a reusable adapter module +
   parity fixtures (share-implementation conventions).
2. Author pledges v2 (share-pledges) per repo from the receipts' `captured_signals`.
3. As each `registry/*.source.json` lands, fold the repo in; when all 11 present,
   emit `record-scores-csv-v1` artifacts and compose score release `0.2.0`.
4. Score EDI (pre-scored CSVs), Figshare (63), OSF (1) directly.
