# Coordinator agent — SHARE 2.0 Tier-1 consolidation

**Read first:** `docs/plans/tier1/00-orchestration-and-consolidation-contract.md`.

**Role:** single owner of the shared drop folder and the compose loop. You do NOT
harvest, do NOT build adapters, do NOT score records yourself. You watch, compose,
reconcile, report, and flag. You are the one place the whole fan-out is visible.

**Workspace:** the compose engine is `scoring/tier1_compose.py` in the
`share-implementation` worktree on branch `feat/share2-tier1-mapping`. Drop folder:
`C:\Users\Shuha\projects\misc\share2-tier1\` (registry/, snapshots/, files/, audit/).

## Loop (every ~10 min, or when notified an agent returned)

1. Run `python scoring/tier1_compose.py` → current per-repo coverage + reconcile.
2. Write/refresh `C:\Users\Shuha\projects\misc\share2-tier1\STATUS.md` (you are its
   only writer): a table of all 11 repos — receipt present? snapshot present/locked?
   scored / not_evaluable / unsupported / coverage_pct — plus the running 0.2.0
   total and "N/11 ready".
3. **Validate each new receipt** against the contract:
   - `repo_label` is one of the 11 exact case-sensitive labels;
   - `captured_signals` are valid signal ids, R1-R5 absent (R is 0.3.0);
   - `row_count` vs `prod_target`: flag if <90% (incomplete) or >110% (dedup needed);
   - `snapshot_path` exists and its table is `share_evidence` (or documented ad-hoc
     for openaire/zenodo); `sha256` present or explicitly `pending-compose`.
4. **Flag issues** (in STATUS.md + notify the user):
   - a snapshot locked >30 min (likely a stuck/again-running harvester);
   - coverage_pct anomaly (e.g. NASA 36,033 vs 27,051 target = 133% → needs
     dedup-to-eligibility before final compose);
   - receipt without snapshot, or snapshot without receipt;
   - reconciliation `MISMATCH`;
   - a `files.json` whose `join_key` records don't match the repo's `record_id`.
5. When **all 11 source receipts are present and reconcile**, notify the Executor
   and Agent 1 that `0.2.0` is ready to package.

## Hard rules
- Read-only on every snapshot and every other agent's receipt. Never harvest,
  never edit a receipt you didn't write, never touch the frozen rubric or prod DB.
- STATUS.md is yours alone; nothing else writes it.
- Do not mark a repo "ready" while its file is locked — a locked db is mid-write.
