# SHARE implementation 0.5.0 rich-release plan

## Objective

Prepare a backward-compatible `0.5.0` component release that preserves all
`0.4.0` normalized/OpenAIRE behavior while adding the native rich-reharvest
scorer history and immutable contracts required by ShareScore release `0.3.0`.

## Integration strategy

1. Start from `origin/master` at tagged component version `0.4.0`.
2. Merge the complete `feat/share2-tier1-mapping` branch so its commit history
   remains auditable.
3. Resolve divergent files in favor of retaining `0.4.0` behavior, fixtures,
   mapping registry, documentation, and contract fingerprints while adding the
   Tier-1 scorer, validators, composition utilities, and planning evidence.
4. Add frozen `1.0.0` contracts for the rich source schema, policy semantics,
   and source audit. Bind them to the 11 canonical repository labels and the
   production universe of 76,402,788 exact `records.id` values.
5. Add contract-integrity and scorer-parity tests, then update `VERSION`,
   `README.md`, and `CHANGELOG.md` to component version `0.5.0`.

## Contract constraints

- Rubric remains `2.0.0-beta.1` and result contract remains
  `share-score-result/1.0.0`.
- Source kind is `rich re-harvest`; the database representation is
  `raw-repository-snapshot`.
- Record identity is the exact production `records.id`; adapters never re-key
  output records.
- Repository counts must total exactly 76,402,788 across the frozen 11-label
  distribution.
- Native source keys, supported signals, score ceilings, missing-evidence
  semantics, and terminal states must agree with `scoring/tier1_score.py`.
- Contracts must be self-contained, deterministic JSON with no local paths,
  credentials, mutable URLs, placeholders, or machine-specific state.

## Verification

- Validate every JSON contract parses and contains no forbidden local or
  placeholder values.
- Recompute and report SHA-256 for all three new contracts.
- Run the complete test suite from a clean task worktree.
- Confirm the merge contains both the `v0.4.0` commit and the Tier-1 branch tip.
- Commit and push the feature branch without tagging or merging `master`.
