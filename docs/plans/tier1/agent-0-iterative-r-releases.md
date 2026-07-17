# Agent 0 handoff — iterative R-bucket releases (0.4.x incremental)

_Author: Coordinator. 2026-07-17. Consumes Agent 5 Zenodo REST receipts._

## Intent

R (Reusability, R1–R5) is decided from depositor file lists. Those arrive
unevenly: OpenNeuro / EDI / Dryad(68,164) / Zenodo-sample / GEO are banked now,
but full Zenodo (1,287,450) trickles in over ~2 days via 2-hourly REST receipts.

**Do not block on 100% Zenodo.** Publish R as a monotonic chain of small
releases. Each one only *adds* R coverage; nothing already scored regresses.

## Version line (internal semver ↔ public label)

| Internal | Public | Contents |
| --- | --- | --- |
| `0.3.0` | "SHARE 3.0" | rich S/H/A/E over frozen 76,402,788. R = source_missing everywhere. **First deploy.** |
| `0.4.0` | "3.1" | first R cut — folds in ALL R evidence banked at cutover (OpenNeuro, EDI, Dryad 68,164, Zenodo sample 19,786, GEO). |
| `0.4.1`, `0.4.2`, … | "3.2", "3.3", … | one per Zenodo coverage milestone as receipts land, up to full Zenodo. |

Keep internal semver as the source of truth; "3.x" is display only.

## Invariants — MUST hold on every 0.4.x release

1. **Rubric frozen** `2.0.0-beta.1`; `semantic_contract_sha256` unchanged.
2. **`eligible_record_count = 76,402,788`** constant.
3. **Record status set is UNCHANGED across R updates.** S/H/A/E already decide
   each record's status (scored / not_evaluable / unsupported / failed). R only
   raises `total_score` and flips R signal masks from `source_missing` →
   `evaluable`. So **not-evaluable stays ~1,441 across the entire 0.4.x line.**
   - Consequence: the `/metrics/live` not-evaluable count is a *stable* signal
     across 0.4.x. The metric that MOVES is mean `total_score` and R coverage —
     expose a new `rCoveragePct` field so the UI/watcher can track R progress.
4. **Monotonic.** A record with R scored in `0.4.k` stays scored in `0.4.(k+1)`.
   Only `source_missing → scored` transitions are allowed. No `total_score`
   decrease unless an explicit `correction: true` flag is set on that release.
5. **Idempotent.** Re-running a batch yields byte-identical output, keyed by
   `record_id` + receipt `sha256`.

## Data flow (per receipt)

1. **Agent 5 drops**, every ~2h:
   - `files/zenodo.files.<batch>.db` (record_id / native_key → filenames)
   - `registry/zenodo.files.<batch>.json` — receipt `sha256`, batch index,
     cumulative Zenodo coverage count.
2. **R-score new records only** with the validated detectors (do not
   reimplement): `Rc1→R1` (doc), `Rc3→R2` (code), `Rc4→R3` (manifest),
   `Rc7→R4` (non-opaque), `Rc8→R5` (named). Reference implementation:
   `scoring/tier1_score_r.py` (`score_r(filenames)` in this worktree).
3. **Merge into production-keyed rows.** For each newly-filed record: set the R
   bucket, flip R signal masks, recompute `total_score` and the score digest
   (reuse `build_score_digest` verbatim). Leave S/H/A/E untouched.
4. **Re-emit changed shards only** (see below), bump `0.4.k → 0.4.(k+1)`.
5. **Validate + publish** via `share2_release_orchestrator.py`, changed-shard
   swap. Retain the parent release-config immutable for rollback.

## Cheap re-emit (why this is fast)

Sharding stays `sha256-record-id-mod-v1`. A Zenodo batch touches only the shards
that contain those `record_id`s. **Re-emit just those shards**; every other
shard is byte-identical to the parent and its manifest hash is unchanged. So a
+5% Zenodo batch rewrites a small fraction of shards, not the whole 76.4M.

## release-config additions (0.4.x)

```
source.kind            = "rich re-harvest + R (incremental)"
source.parent_release  = "<previous 0.4.(k-1)>"     # monotonic chain anchor
source.r_coverage      = { openneuro: "full", edi: "full", dryad: 68164,
                           zenodo: "<cumulative>/1287450", geo: "<n>" }
source.zenodo_receipt_sha256 = "<batch hash>"
source.zenodo_batch_index    = <int>
metrics.rCoveragePct   = <cumulative R-scored / eligible * 100>
```

## Publish cadence (avoid version spam)

Don't cut a release every 2h if churn is tiny. Recommended:
- `0.4.0` at cutover (all banked R).
- Then **one release per +10% Zenodo coverage OR once daily**, whichever comes
  first, until 100% → final release in the line.
- 2-hourly receipts still land and accumulate; they just batch into the next
  scheduled release.

## Per-increment validation (extend validate_handoff.py)

- Row count == 76,402,788 (unchanged).
- Status distribution == parent (**assert not-evaluable delta == 0**).
- R-scored count strictly **≥** parent.
- `total_score` per changed record strictly **≥** parent (monotonic), unless
  `correction: true`.
- Digests recomputed for all changed rows; **unchanged shards byte-identical to
  parent** (hash compare against parent manifest).

## Rollback

Monotonic + immutable parent chain ⇒ rollback = republish the parent
release-config. No recompute, no data loss.

## One-line summary for Agent 0

Ship `0.3.0` now (no R). Then run a monotonic `0.4.x` loop: each Agent 5 Zenodo
receipt adds R to its records, re-emits only the touched shards, bumps the patch
version, and publishes — status counts frozen, `rCoveragePct` climbing, until
Zenodo hits 100%.
