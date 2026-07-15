# OpenAIRE exact open-mapping plan

Version: `0.2.0`

Status: implemented and verified

## Goal

Release `share-implementation` `0.4.0` with a backward-compatible normalized
snapshot adapter update that recognizes only the 34 audited OpenAIRE license
strings and the audited `embargo` access alias. Preserve missing and unknown
evidence as non-evaluable.

## Scope

- Add a pinned, scheme-labelled registry whose source keys are matched after
  case-folding and whitespace normalization, with punctuation and URL bytes
  otherwise preserved.
- Classify the 34 approved license keys as permissive or restrictive and map
  them to canonical IDs.
- Map exact access value `embargo` to canonical `embargoed`.
- Explicitly deny the audited PDM, RightsStatements.org In Copyright, HAL
  copyright, public-domain-mark, and other governance-decision values.
- Keep every other unknown value non-evaluable; do not infer from substrings.
- Bump the component to `0.4.0` and the adapter identity to `1.1.0`.

## Verification

- Pin and validate the registry bytes and include its digest in adapter
  identity.
- Test every approved alias through the public scoring path.
- Test near misses for every registry scheme and every explicit exclusion.
- Run the focused normalized-adapter tests and the complete offline suite.

## Release boundary

This change builds scoring semantics only. It does not mutate score release
`0.1.0`, rescore production data, create a Git tag, or deploy.

## Implementation result

- Component: `0.4.0`
- Adapter: `1.1.0`
- Registry: `1.0.0`
- Registry SHA-256:
  `e3eaae114b03d5235734c2b30facc4ca417949b5f1dce59f8b7d4a36e79da348`
- Adapter SHA-256:
  `f9f2e23b6f98f5b782421756002fa3ecb8f3d9e3c7b2a40357d8ba4226f07604`
- Scorer SHA-256:
  `5515cfcb5d3447c0a6e7198c03ab16e056908265c0139496466e69895a90add4`

The source audit grouped 740,112 rows under the 34 approved strings. Direct
parity against adapter `1.0.0` found that one 57-row malformed Creative Commons
URL was already accepted by its legacy URL search. Therefore the projected
net release change is 740,055 newly recognized license rows plus 885 access
rows, or 740,940 OpenAIRE records moving from not evaluable to scored. A
production run must reconcile that projection before publication.
