# Agent 2 — release 0.2.0 partial compose (audited)

**Date:** 2026-07-15. Coverage compose via `scoring/tier1_compose.py`, applying
Agent 6's provenance verdicts. Reconciles per repo.

## Result (4 of 11 repos ready)

| repo | eligible | scored | not_evaluable | unsupported | supported signals |
| --- | ---: | ---: | ---: | ---: | ---: |
| openaire | 73,443,566 | 73,443,566 | 0 | 0 | 7 (S3,S4,H5,A1,A2,A3,A5) |
| zenodo | 1,328,100 | 1,328,100 | 0 | 0 | 14 |
| nasa | 36,033 | 36,033 | 0 | 0 | 7 |
| OpenNeuro | 1,818 | 1,818 | 0 | 0 | 11 |
| **TOTAL** | **74,809,517** | **74,809,517** | **0** | 0 | reconciles OK |

GEO snapshot present but still being written by Agent 3 (file locked) — auto-includes on next run. ClinicalTrials/Dryad/SRA snapshots on disk, receipts pending.

## Why not_evaluable collapsed to 0 (the audited headline)

Release `0.1.0` scored 15,712,272 of 76,402,788 (60,045,960 not_evaluable). Under
Tier-1, the 4 ready repos alone score 74.8M — nearly 5x the entire `0.1.0`
scored count — with zero not_evaluable.

The collapse is driven by OpenAIRE (96% of corpus). Agent 6 ground-truthed
`has_descriptions` (H5) and `has_contributors` (S3) against the live OpenAIRE
Graph and found them **observed presence for every record** (a `false` is real
absence, zero false-negatives). So every OpenAIRE record is now *evaluable* on at
least those signals → `scored` (an evidenced result), not `not_evaluable` ("we
couldn't look"). That is the entire point of Tier-1: convert "couldn't look" into
"looked, found little."

## Honest framing (two different numbers)

- **Coverage / evaluability:** ~100% scored, ~0 not_evaluable. "We evaluated the record."
- **Documentation quality:** OpenAIRE has 49,565,462 records (67.5%) with >=1
  *positive* documentation signal; the remaining scored records are evidenced
  zeros (evaluated, documents little). Mean SHARE scores stay low by design (strict
  25-signal rubric). Tier-1 raises coverage, not score levels.

## Audited signal rules applied

- **OpenAIRE supported:** S3, S4, H5, A1, A2/A3, A5. Dropped S1 (`has_geoLocations`)
  and E4 (`has_version`) — Agent 6 flagged both as importer defaults (uniform
  false). Access/license null = source_missing (verified, never "closed").
- **Zenodo supported:** S1(locations), S2(dates), S3(authors, NOT contributors
  boolean), S4(keywords, NOT subjects boolean), H1(method), H4(reference),
  H5(description), A1, A2/A3, E1/E2(related_identifiers), E2(supplement_tie),
  E3(grants), E4(version). Per Agent 6's mapping traps.
- **Canonical repos (nasa, openneuro, +CT/GEO/SRA/Dryad):** scored = any captured
  `share_evidence` signal column non-null.
- **R1-R5 unsupported for all** (decoupled to 0.3.0).

## Remaining for full 0.2.0

1. GEO/ClinicalTrials/SRA/Dryad receipts finalize (Agents 3/4) -> auto-compose.
2. EDI (pre-scored CSVs), Figshare (63), OSF (1) scored by Agent 2.
3. Per-record `record-scores-csv-v1` artifacts (total/bucket/masks) for the DB load.
4. Pledges v2 (task 3) reflecting audited supported sets.
5. Hand to Agent 1 for Azure publish.
