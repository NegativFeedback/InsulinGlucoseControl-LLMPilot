# Generated model artifacts

Everything in this directory is **generated** by `gen/generate.jl` and is
committed deliberately. Do not edit by hand — regeneration overwrites.

The source of truth is `src/models/hovorka.jl`. These files are a
compilation of it.

Committing build artifacts is a real tradeoff, taken on purpose: it is what
lets the runtime package drop ModelingToolkit. The cost is that generated
code can silently drift from the equations it claims to represent, which is
the main risk of this whole approach. Two guards:

- every file carries a `SourceHash` of the symbolic source
- `gen/check_provenance.jl` fails if the hash no longer matches
- `test/test_baked_equivalence.jl` asserts the baked and live-symbolic
  models agree numerically over a reference trajectory

Run all three in CI. Drift should be a failed build, not a wrong result in
a paper.

Regenerate:

```
julia --project=gen gen/generate.jl
julia --project=gen gen/check_provenance.jl
```
