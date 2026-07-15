# Executor build log — SHARE 2.0 Tier-1 (Agent 2 build items)

Owner: Executor. Progress on `executor-agent.md` task items. Coordinator owns
`STATUS.md`; this file is the Executor's own commit-visible log.

## Item 1 — per-record `record-scores-csv-v1` artifacts — IN PROGRESS

`scoring/tier1_score.py`. Reuses the frozen emitter primitives verbatim so the
artifacts stay load-compatible with the production sidecar tables:
`_masks_from_states`, `terminal_status_code`, `build_score_digest`,
`CSV_FIELDS`, `shard_index_for_id` (`sha256-record-id-mod-v1`), and the frozen
25-signal bit order from `candidate_signal_ids`. Only the audited RICH-snapshot
signal mapping is new — the frozen normalized-production policy cannot express
the Tier-1 supported sets, so scoring is repo-specific while every downstream
byte flows through the reused primitives.

Output: `misc/share2-tier1/scores/<repo>/<repo>-shard-*.csv` + one
`<repo>.record-scores-manifest.json` (committed; CSVs gitignored — payload).

### NASA — VALIDATED (format proof, small canonical repo)
- 36,033 records → 4 shards, reconciles: `input = scored(36,033) + unsupported(0)
  + not_evaluable(0) + failed(0)`, matching the compose engine.
- Full backend-invariant check passed on every row: header == `CSV_FIELDS`;
  mask nesting (passed ⊆ evaluable ⊆ supported; source_missing ⊆ supported and
  disjoint from evaluable/failed); `total_score == 4·popcount(passed_mask)`;
  bucket sums == total; shard membership == `sha256(id) mod N`; `score_digest`
  recomputes deterministically; manifest per-shard sha256 parity.
- Distribution (ceiling 28 = 7 supported ×4): mean 23.49; 28→13,077, 24→5,408,
  20→17,391, 16→157. source_missing_records=22,956 (geographic/formats sparse).

### AUDIT DIVERGENCE FLAGGED — OpenAIRE S3
`tier1_compose.py` lists OpenAIRE supported = `[S3,S4,H5,A1,A2,A3,A5]`, but
**Agent 6's provenance verdict forces S3 (`has_contributors`) → `not_evaluable`
(importer_mismap)**: the boolean tracks author/creator presence, not the
contributors field (P(absent|TRUE)=0.812). Crediting S3 would fabricate
evidence, violating the hard rule "never turn a NULL/importer-default into
evidence." The scorer therefore uses the **Agent-6 supported set
`{S4,H5,A1,A2,A3,A5}` (ceiling 24)** and marks `S1,S3,E4` `not_evaluable`.
The compose *scored count* is unaffected (H5 = `has_descriptions` is non-null for
every record, so every record stays evaluable → scored). Only per-record scores
lose the fabricated S3 points for ~32M records. `tier1_compose.py`'s `supported`
list should be corrected to match (count math unchanged).

## Items 2-4 — pledges v2, fold CT/GEO/SRA/Dryad, package 0.2.0 — NOT STARTED
