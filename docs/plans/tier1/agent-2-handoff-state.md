# Agent 2 -> Executor handoff — current build state (2026-07-15)

Read alongside `executor-agent.md` (your tasks) and
`00-orchestration-and-consolidation-contract.md`. This is the exact state so you
start productively. Coordinator (separate session) owns the compose loop + STATUS.md.

## What is DONE (don't redo)

- **Coverage compose engine:** `scoring/tier1_compose.py` — reconciles per-repo
  coverage. 7/11 repos: 74,856,227 scored, 0 not_evaluable, reconciles clean.
- **Audited signal rules** are encoded there and documented in
  `agent-2-compose-0.2.0-partial.md`. Agent 6's verdicts: `audit/SUMMARY.md` +
  `audit/OpenAIRE.provenance.json` / `Zenodo.provenance.json` in the drop folder.
- **Receipts written** by me: openaire, zenodo, edi, figshare, osf. Others by
  Agents 3/4: nasa, openneuro, geo (+ CT/SRA/Dryad landing).

## What is YOURS to build (not started)

1. **Per-record `record-scores-csv-v1` artifacts.** The compose engine only proves
   aggregate coverage; it does NOT emit per-record score rows. That's the release
   payload. **Reuse the existing adapter** — the normalized-snapshot adapter in
   `share-implementation` (branch `feat/share-2-sync`,
   `docs/plans/2026-07-14-normalized-production-snapshot-adapter-plan.md`, section
   "Streaming batch contract") already emits `record-scores-csv-v1` with masks from
   flattened records. Point it at the RICH snapshots with the audited mapping; do
   not write a new emitter from scratch.
   - Field order + mask invariants: backend
     `src/scoring/share2/share2-scoring.identity.ts` (`buildScoreDigest`,
     `validateTerminalScore`) and `share2-scoring.types.ts`. Rules: bucket score is
     a multiple of 4 in [0,20]; `totalScore = 4 * popcount(passedMask)`; masks
     nest (passed ⊆ evaluable ⊆ supported; sourceMissing/failed ⊆ supported, disjoint
     from evaluable). Emit the dedicated `sourceMissingMask`.
   - Shard OpenAIRE (73M) via `sha256-record-id-mod-v1`; no single 73M-row CSV.
2. **Pledges v2** (share-pledges, new version) per repo from receipt
   `captured_signals` + Agent 6 verdicts. R1-R5 `unsupported` (0.3.0). Ceiling =
   supported_count * 4, verified.
3. **Fold in CT/GEO/SRA/Dryad** when their receipts land (Coordinator will signal).
4. **Package `0.2.0`** (coverage manifest + artifacts + semantic identity: rubric
   hash, scorer/adapter/pledge shas, source snapshot shas) and hand to **Agent 1**.

## Gotchas the audit already settled (obey exactly)

- **OpenAIRE:** supported = **S4, H5, A1, A2, A3, A5** (ceiling 24). DROP **S3**
  (`has_contributors` — Agent 6 FINAL: importer mismap, tracks authors not
  contributors), S1 (`has_geoLocations`) and E4 (`has_version`) — importer defaults.
  S4: don't credit machine FOS/SDG subjects. Null access/license = `source_missing`,
  never "closed".
- **Zenodo:** S4 from raw `keywords` (NOT the `subjects` boolean); S3 from raw
  `authors` (NOT `contributors` boolean); S2 from `dates` (NOT `publication_date`).
- **R1-R5 unsupported** everywhere in 0.2.0.
- **Dedup NASA** (36,033 harvested vs 27,051 eligible) to the frozen eligibility
  target before final artifacts.
- Never touch the frozen rubric / `semantic_contract_sha256`. Outcomes never score.

## Coordination protocol

- Read snapshots/receipts read-only. Do NOT write `STATUS.md` (Coordinator's).
- Commit to `feat/share2-tier1-mapping`. When artifacts for a repo are ready, note
  it in your commit; the Coordinator watches and reconciles.
