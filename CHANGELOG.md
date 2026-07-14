# Changelog

All notable changes to `share-implementation` are documented here.

## [0.2.0] - 2026-07-13

### Added

- Vendored the validated-candidate SHARE `2.0.0-beta.1` rubric manifest with its upstream receipts and fingerprints.
- Added an explicit opt-in scorer for caller-supplied tri-state decisions across the exact 25-signal beta contract.
- Added deterministic contract-parity fixtures and tests that require a fixed denominator of 25, four points per present signal, and exclusion of outcome metrics.

### Changed

- Labeled the existing inline repository scorer and validation artifacts as a legacy methodology prototype; their historical filenames and numerical outputs remain available.
- Removed the unpublished and unused `share-framework` package from runtime installation instructions.

### Not included

- No repository adapter was added or claimed.
- No production dataset was rescored.
- SHARE `2.0.0-beta.1` remains a non-live, non-adopted candidate.
