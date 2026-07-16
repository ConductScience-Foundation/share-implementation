# Release numbering alignment — DECIDED 2026-07-15

Two lanes were independently building `0.2.0`. Resolved to Agent 0's existing
scheme. This doc is the authority; earlier Tier-1 docs that say "0.2.0" mean the
release now numbered **0.3.0**.

## Canonical release map (rubric 2.0.0-beta.1)

| Release | Source | Owner (compose) | Publisher | Status |
| --- | --- | --- | --- | --- |
| `0.1.0` | normalized (thin) snapshot | Agent 0 | Agent 0 (Azure) | LIVE |
| `0.2.0` | normalized snapshot, improved adapter | Agent 0 | Agent 0 (Azure) | pilot accepted; proceeds unchanged |
| **`0.3.0` "native"** | **rich DuckDB re-harvest, S/H/A/E** | **Executor (Tier-1)** | **Agent 0 orchestrator** | composing (8/11) |
| **`0.4.0`** | **rich re-harvest + R bucket** | Executor (Tier-1) | Agent 0 orchestrator | after Agent 5 file harvest |

## The merge — ONE publish path

- **Executor (Tier-1)** owns: the rich data, the Agent-6-audited signal mapping,
  and the per-record `record-scores-csv-v1` artifacts. Emit to Agent 0's result
  contract `share-score-result-1.0.0` (sha256
  `15511852313787f6015fecdcc2a009353d9ce4015cb794d3b631595367a78b3e`).
- **Agent 0** owns: the Azure sidecar tables, `share2_release_orchestrator.py`,
  the `score-releases/<v>/release-config.json` + validator, and the publish gate.
- Executor writes a `0.3.0` release-config with `source.kind = rich re-harvest`
  (NOT `normalized-production-snapshot`) and hands the artifacts to Agent 0's
  orchestrator. Agent 0 composes + publishes `0.3.0`. **No second publish path.**

## What each agent does differently now

- **Agent 0:** keep shipping `0.2.0` (normalized) as-is. Reserve `0.3.0` for the
  Tier-1 native artifacts — do NOT rescore the normalized snapshot for `0.3.0`;
  its source is the rich re-harvest coming from the Executor.
- **Executor:** everything you were building as "0.2.0" is **`0.3.0`**; the R
  release is **`0.4.0`**. Package to Agent 0's result contract + orchestrator.
- **Coordinator (me):** STATUS.md tracks both lanes; signal Agent 0 when the
  Executor's `0.3.0` artifacts + release-config reconcile for all 11 repos.

## 0.3.0 eligibility = FROZEN production universe — MODEL A (DECIDED 2026-07-15)

**Binding target:** Agent 0's `share2-rich-handoff-contract-v1.0.0`
(`docs/ops/share2/score-releases/0.3.0/` on ShuhanCS/sharescore main). Its
`release-config-1.2.0` schema hard-requires (`const`) `eligible_record_count =
76402788`, the frozen per-repo counts (sra 644492, ct 570636, geo 273676, zenodo
1287450, openaire 73442068 …), and `record_id_universe = "production-record-id-
universe"` digested over exact production `records.id`.

**RETRACTED:** the earlier "0.3.0 has its own rich eligibility" note was wrong.
`0.3.0` scores the SAME 76,402,788 production records as 0.1.0/0.2.0, enriched —
this preserves platform continuity (users see the same datasets, better scored).

**Executor reframes to Model A:**
- Key every output row by production `records.id`; the universe is the 76,402,788
  production records, NOT the rich snapshot rows.
- Join rich fields ON by DOI/native accession: `production LEFT JOIN rich`.
- Hit the frozen per-repo counts; rich-extra records are dropped; production
  records with no rich match get `source_missing` (may be `not_evaluable`).
- Granularity joins required: SRA (bioproject), Dryad (version DOI → concept),
  OpenNeuro (rich < production by 55). Audited scoring rules (Agent 6) carry over
  unchanged — only the framing/keys change.
- Dependency: the production `records.id ↔ doi ↔ repository` universe export from
  Agent 0's snapshot.

## Unchanged
Rubric stays frozen `2.0.0-beta.1` for every release. `0.1.0`/`0.2.0` are never
rewritten. Agent 6 verdicts (drop OpenAIRE S3/S1/E4; Zenodo keyword/author/date
mapping) apply to `0.3.0`+.
