# `tex/` — derivations, justifications, and design rationale

`main.tex` holds the mathematics and reasoning that do not belong in code
docstrings or the Documenter pages under `docs/`.

## Building

```bash
cd tex && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The bibliography is **shared, not duplicated**: `\bibliography{../docs/src/refs}`
points at the same `refs.bib` that DocumenterCitations uses for `docs/`. Do not
copy `refs.bib` into this directory — two bibliographies drift.

## The traceability contract

Every substantive claim in `main.tex` is one of three kinds, and is marked:

| marker | meaning |
|---|---|
| `\cite{...}` | the claim is from the literature; the reference is where to check it |
| **Rationale** | reasoning original to this work, argued in full because no citation exists |
| **Measured evidence** | a claim resting on numbers from this codebase, reproduced with conditions and date |
| **Unverified** | not independently checked; treat as open |

## Cross-references, both directions

Sections carry a `TEX:<tag>` anchor naming the file and identifier that
implements them. The same tag appears in a comment at the corresponding point
in the source, so either direction is one grep:

```bash
grep -rn "TEX:hovorka-massbalance" src/ tex/
```

Tags are deliberately **not** line numbers. This repository is scheduled for a
hand-written re-implementation; line numbers will all be invalid afterwards,
while a grep-able tag survives moves and renames. When porting a file, carry
its `TEX:` tags across and the document stays accurate for free.

Currently anchored: `units`, `fidelity`, `hovorka-eqs`, `hovorka-piecewise`,
`hovorka-massbalance`, `capability-traits`, `state-trace`,
`commanded-delivered-reported`, `ukf`, `scaled-covariance`, `nees`, `nmpc`,
`mpc-solvers`, `gain-schedule`, `kovatchev`, `fim`, `probe-budget`,
`waveforms`, `ope-is`, `ope-tiers`, `ope-coverage`, `identifiability`,
`cohort`, `ohio`, `metrics`, `baked`, `patient-params`.
