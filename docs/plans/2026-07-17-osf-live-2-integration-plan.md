# OSF live 2.0 integration plan

## Audience

This is an internal implementation note for the SHARE 2.0 release agents.

## Scope

Integrate Agent 8's OSF production record into the SHARE 2.0 live `0.4.0`
compatibility-plus-R path without changing the frozen production universe.

## Decisions

- Use the production OSF source manifest as the registry source of truth:
  `record_count = 1`, `supported_count = 20`, `ceiling = 80`.
- Keep the bulk OSF expansion separate. The expansion rows are not part of the
  frozen `eligible_record_count = 76,402,788` release.
- Bind the pledge to rubric `2.0.0-beta.2`, interpretability map `1.0.0`, and
  the beta.2 semantic SHA-256 already frozen in
  `contracts/share-rubric-2.0.0-beta.2.json`.
- Preserve the OSF label exactly as `OSF`.

## Edits

- Fill `docs/plans/tier1/pledges-v2/osf.pledge-v2.json` with OSF's 20
  production-supported signals.
- Update the OSF entry in
  `docs/plans/tier1/tier1-pledge-supported-sets.json` from unsupported to
  snapshot-backed, ceiling-verified support.
- Bump `share-implementation` from `0.6.0` to `0.6.1` for the registry
  integration.

## Verification

- Validate edited JSON with PowerShell JSON parsing.
- Run the focused beta.2 contract and rich policy tests.
- Confirm no edited file changes `eligible_record_count = 76,402,788`.
- Snapshot SHA-256 verification is required before publish; at integration time
  `osf.db` was locked by another process, so publish must wait until the file can
  be read and its hash checked against `snapshots/osf.db.sha256`.
