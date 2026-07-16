# Executor blocker — eligibility filter for over-harvested repos

**Status:** BLOCKED on input. Scoring is done; the eligibility restriction is not
derivable from anything on disk.

## What the Coordinator asked
Dedup CT / SRA / NASA to the frozen eligibility target so the release sums to
76,402,788:
- ClinicalTrials 594,066 → 570,636 (−23,430)
- SRA 688,060 → 644,492 (−43,568)
- NASA 36,033 → 27,051 (−8,982)

## Why it is not "dedup" — and why it's blocked
For all three repos the snapshot has **zero duplicate record_ids**
(`COUNT(*) == COUNT(DISTINCT record_id)`), `dedup_key: null` in every receipt,
and no eligibility/status flag column. The over-harvest is not duplication — the
live source universe grew past the frozen 0.1.0 eligibility set (the SRA receipt
says so: "~688061 live vs spec target 644492"). So the operation required is
**restrict to the frozen 0.1.0 eligibility record_id set**, not de-duplicate.

That id-set is not present anywhere reachable: not in the snapshots, not in the
receipts, not in the drop folder, not in `share-implementation`/`sharescore`.
It lives in release 0.1.0 on Agent 0/1's Azure sidecar. Truncating to the target
COUNT by any local rule (first-N, lowest-id, hash) would arbitrarily drop records
that may be eligible and keep ones that are not — fabricated eligibility. Not done.

## What IS done (correct, non-final)
All 7 currently-scoreable repos scored with `tier1-0.3.0-<repo>` labels over the
**full harvest**, all `scored`, 0 not_evaluable, per-row invariants + reconcile:
openaire 73,443,566 · zenodo 1,328,100 · nasa 36,033 · openneuro 1,818 ·
edi 46,710 · clinicaltrials 594,066 · sra 688,060 = **76,138,353** (full).
Eligibility-filtered these become **76,062,373**; + figshare 63 + osf 1 =
76,062,437; remaining 340,351 = geo (273,676) + dryad (~66,675) targets → the
full corpus 76,402,788 reconciles once GEO/Dryad land and the filter is applied.

## Unblock — need ONE of:
1. The frozen 0.1.0 eligibility `record_id` list per repo (clinicaltrials, sra,
   nasa), or
2. A deterministic, documented selection rule the release will stand behind.

Then the filter is trivial and non-destructive: score with
`WHERE record_id IN (<frozen set>)` (or post-filter the emitted CSV shards on the
same set) and the manifests reconcile to the frozen targets. No re-mapping,
no score change per record — only row selection.
