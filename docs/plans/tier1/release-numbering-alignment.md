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

## 0.3.0 has its OWN eligibility manifest (CORRECTION 2026-07-15)

`0.3.0` native scores a **freshly API-harvested cohort**, which does NOT equal the
frozen normalized-snapshot eligibility (`76,402,788`) that `0.1.0`/`0.2.0` use.
Repo counts differ legitimately: SRA 688,060 (vs 644,492 — biosample vs
BioProject universe), Dryad 71,429 distinct datasets (vs 108,768 counting
versions), CT 594,066 (vs 570,636), NASA 36,033 (vs 27,051), Zenodo 1,328,100.

**Therefore:**
- `0.3.0` release-config `source.eligible_record_count` = **sum of the rich-harvest
  cohort** (each repo's distinct snapshot rows), NOT 76,402,788.
- Dedup means **distinct `record_id` within a snapshot only**. Do NOT trim repos
  down to the frozen production counts — that was an incorrect earlier instruction.
- Each repo reconciles `eligible = scored + unsupported + not_evaluable + failed`
  against ITS OWN rich snapshot count. The compose already does this correctly.
- `source.kind = rich re-harvest` and its own source-snapshot manifest hashes make
  `0.3.0` a distinct, self-consistent release from Agent 0's `0.2.0`.

## Unchanged
Rubric stays frozen `2.0.0-beta.1` for every release. `0.1.0`/`0.2.0` are never
rewritten. Agent 6 verdicts (drop OpenAIRE S3/S1/E4; Zenodo keyword/author/date
mapping) apply to `0.3.0`+.
