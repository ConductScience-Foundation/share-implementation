# Beta2 Artifact Re-key Plan

## Goal

Prepare completed local beta2 artifact sets for fresh database score-run UUIDs
without altering their record identities, scores, terminal states, or evidence.

## Rules

1. The source manifest must be `tier1-record-scores-manifest/2.0.0` and use
   the backend `record-scores-csv-v1` header.
2. A canonical UUID replaces the source score-run ID in every row.
3. Every score digest is recomputed with the new UUID. No other score field or
   evidence pointer is changed.
4. Shard hashes and byte counts are recomputed. Evidence sidecars and dead
   letters are linked or copied unchanged.
5. This creates import-ready artifacts only. It does not publish a score run or
   move a public release pointer.
