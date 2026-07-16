# Executor agent — SHARE 2.0 Tier-1 build (Agent 2's remaining task items)

> **RENUMBER (2026-07-15):** everything below that says "0.2.0" is now **`0.3.0`
> "native"**; the R release is **`0.4.0`**. Agent 0 owns `0.2.0` (normalized).
> You do NOT run a separate publish — feed per-record artifacts + a `0.3.0`
> release-config (`source.kind = rich re-harvest`) into Agent 0's
> `share2_release_orchestrator.py`. See `release-numbering-alignment.md`.

**Read first:** `docs/plans/tier1/release-numbering-alignment.md`,
`docs/plans/tier1/00-orchestration-and-consolidation-contract.md`, and
`docs/plans/tier1/agent-2-compose-0.2.0-partial.md` (the audited mapping).

**Role:** run the remaining Agent-2 *build* items toward release `0.2.0`, while the
Coordinator watches the fan-out and composes coverage. You produce the artifacts a
release actually needs; the Coordinator does not build, you do not coordinate.

**Workspace:** `share-implementation` worktree, branch `feat/share2-tier1-mapping`.
Commit here. Coordinate only through the drop folder + receipts.

## Task items (in order)

1. **Per-record score artifacts (`record-scores-csv-v1`).** The compose engine
   `scoring/tier1_compose.py` proves coverage; now emit the per-record rows the DB
   load needs: for each repo, `record_id, status, total_score, bucket_scores{S,H,A,E,R},
   supportedMask, evaluableMask, passedMask, sourceMissingMask, failedMask`. Use the
   audited signal rules already encoded for OpenAIRE/Zenodo and the canonical
   `share_evidence` rule for the rest. Shard OpenAIRE (73M) — no single monster CSV.
2. **Pledges v2** (`share-pledges`, new version). One per repo from its receipt's
   `captured_signals` + Agent 6 verdicts (audit/SUMMARY.md). R1-R5 `unsupported`
   (deferred to 0.3.0). Compute and verify each ceiling = supported_count * 4.
3. **Fold in CT/GEO/SRA/Dryad** as their receipts land: confirm the canonical rule
   scores them correctly; handle any repo-specific quirk (e.g. SRA sparse fields).
4. **Assemble the `0.2.0` release package**: coverage manifest (per-repo eligible/
   scored/unsupported/not_evaluable/failed, reconciled) + the per-record artifacts +
   the semantic identity (rubric hash, scorer, adapter, pledge, source snapshot
   shas). Hand to **Agent 1** for the Azure sidecar load + active-pointer publish.

## Hard rules
- Never modify the frozen rubric or its `semantic_contract_sha256`.
- Never turn a NULL / importer-default into an observed negative — follow Agent 6's
  verdicts exactly (drop OpenAIRE S1/E4; Zenodo use keywords/authors/dates).
- Outcomes (citations/views/downloads) never feed a signal.
- R1-R5 unsupported in 0.2.0; they belong to 0.3.0.
- Dedup any repo whose harvest exceeds prod eligibility (e.g. NASA 133%) to the
  frozen eligibility target before final artifacts.
