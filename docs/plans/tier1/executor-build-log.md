# Executor build log — SHARE 2.0 Tier-1 (Agent 2 build items)

Owner: Executor. Progress on `executor-agent.md` task items. Coordinator owns
`STATUS.md`; this file is the Executor's own commit-visible log.

## Item 1 — per-record `record-scores-csv-v1` artifacts — DONE (ready repos)

All 5 ready per-record repos scored + validated: **74,856,227 scored rows**
(73,443,566 + 1,328,100 + 36,033 + 1,818 + 46,710), 0 not_evaluable, 0 failed,
0 dead-letter — matches `STATUS.md` ready-total exactly. GEO/CT/Dryad/SRA fold
in under item #3 when the Coordinator signals their receipts.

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

### Ready repos scored + fully validated (per-row invariants + reconciliation)
| repo | rows | shards | status | source_missing | notes |
| --- | ---: | ---: | --- | ---: | --- |
| NASA | 36,033 | 4 | all scored | 22,956 | canonical; mean 23.49 |
| Zenodo | 1,328,100 | 8 | all scored | 0 | complete harvest → evaluable_absent |
| OpenNeuro | 1,818 | 2 | all scored | 1,167 | canonical |
| EDI | 46,710 | 4 | all scored | 0 | pre-scored flag path (complete EML) |
| OpenAIRE | 73,443,566 | 64 | all scored | 71,899,034 | Agent-6 set {S4,H5,A1,A2,A3,A5}; mean ~6.7 |

All 5 finished repos (74,856,227 rows) pass every backend invariant: header ==
`CSV_FIELDS`, mask nesting, `total == 4·popcount(passed)`, bucket sums,
`sha256(id) mod N` shard membership, deterministic `score_digest`, per-shard
sha256 parity, unique ids, and `input == scored+unsup+not_eval+failed+dead`.

Not yet scoreable (Coordinator-gated): **GEO** 31% harvested (85,500/273,676);
**ClinicalTrials/Dryad/SRA** snapshots still mid-write (locked). **Figshare(63)/
OSF(1)** have no snapshot → unsupported, handled at packaging (no scored rows).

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
list should be corrected to match (count math unchanged). CONFIRMED: the
`openaire.source.json` receipt was updated to `captured_signals:
[S4,H5,A1,A2,A3,A5]`, which now agrees with this scorer and Agent 6.

## RENUMBER (a0e1227): "0.2.0" → **0.3.0 "native"**, R release → 0.4.0
Agent 0 owns 0.2.0 (normalized). ONE publish path: Executor emits per-record
`record-scores-csv-v1` to Agent 0's result contract `share-score-result-1.0.0`
(sha `15511852…`, which this emitter already uses) + a `0.3.0` release-config
(`source.kind = rich re-harvest`) into Agent 0's `share2_release_orchestrator.py`.
- Current artifacts carry `score_run_id = tier1-0.2.0-<repo>` — a DRAFT label.
  They prove the pipeline and reconcile; final artifacts regenerate (minutes)
  with Agent 0's `0.3.0` score_run_id scheme at packaging. `score_run_id` is an
  input to every `score_digest`, so it is fixed only once Agent 0's release-config
  contract is known (not on disk locally — handoff dependency).

## Items 2-4 — pledges v2, fold CT/GEO/SRA/Dryad, package 0.3.0 — NOT STARTED
