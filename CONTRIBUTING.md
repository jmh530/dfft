# Contributing to dfft

[Back to dfft](README.md)

## Local investigations

Keep investigation files outside the dfft repository. Use a sibling folder such as `../dfft-investigations/` for research notes, exploratory scripts, benchmark results and third-party comparisons.

When an investigation uncovers a bug, add a focused regression test in `tests/` alongside the fix. Document any change in how people use the library. The build and tests must work without the investigations folder.

## Run the regression suite

Run `dub build` and `dub test` for a quick check of the native package.

Run these commands from [tests/dub-consumer](tests/dub-consumer/dub.json) to check how applications use the local checkout as a DUB dependency.

- `dub run --config=native --skip-registry=all` builds and runs the [backend example](examples/backend.d) without Mir.
- `dub run --config=mir --skip-registry=all` runs the [reference-counted result tests](tests/mir_results.d) through `dfft.mir`. Place the mir-algorithm and mir-core checkouts in `build/mir-algorithm` and `build/mir-core` under the repository root first. The compiler builds the imported Mir modules from these sources. DUB builds dfft separately.

From the repository root, pass one or more compiler names or quoted executable paths to the [test runner](tests/run.d). For example, with both compilers on PATH run

```sh
dmd -run tests/run.d dmd ldc2
```

Run the optional Mir suite separately with the two source directories followed by one or more compilers. It checks contiguous buffers, reference-counted results and the Mir Ddoc example with DIP1000.

```sh
dmd -run tests/run.d --mir ../mir-algorithm/source ../mir-core/source dmd ldc2
```

The suite repeats the buffer tests twice. The DIP1008 run exercises throwing calls in `@nogc` code. The optimized run enables inlining and keeps assertions on to check that a successful transform still reports success after a length error is caught.

The native suite runs the unit tests with default settings and with `-preview=dip1000`. It keeps DIP1000 enabled for [allocation and ownership tests](tests/allocation.d), [release-mode buffer checks](tests/checked.d), [fixed-result stack checks](tests/fixed_stack.d), the optimized [direct DFT comparison](tests/sweep.d) and every D program in `examples/`. Both suites stop at the first failure with a nonzero exit status.

The comparison checks every real and complex forward bin and the normalized round trip for lengths 1 through 513 with `float`, `double` and `real`. It reports the largest forward error divided by length and the largest absolute round-trip error. Both must stay below 100 times the scalar type's epsilon for these signals.

The unit tests check that initializing caller-owned tables and reusing plans and specifications leave the current thread's GC allocation count unchanged. This counter excludes C heap allocations. The [allocator example](examples/allocators.d) also exhausts a small region during setup and verifies that a subsequent transform can reuse the space.

## Check the documentation

To preview the guides and API reference together, [build the local documentation site](site/README.md) with `ddoc-site`. You can run all the checks below without the generator.

Run the [documentation checks](tests/docs.d) from the repository root. The first command tests the Markdown parser. The second checks the documentation using the same Mir source directories and compilers as the Mir suite.

```sh
dmd -unittest -run tests/docs.d
dmd -run tests/docs.d ../mir-algorithm/source ../mir-core/source dmd ldc2
```

The runner generates HTML for all three modules under `build/docs/` with warnings treated as errors. It checks links to sections within each generated page and local inline links in the README, changelog, contributing guide, site preview instructions and Markdown guides under `docs/`. Use relative paths and plain headings for local links. External URLs are skipped.

Each fenced block marked `d` in these Markdown files must be a complete program. Use at least three backticks or tildes and close the block with the same character repeated at least as many times. Mark fragments that readers cannot run on their own as `text`.

The runner compiles and runs each program with DIP1000 enabled and prints the source file and opening fence line. Only examples in [the Mir guide](docs/mir.md) receive the Mir import paths, so native examples can be checked independently of those dependencies.

## Project origins

Codex generated the standalone implementation under the direction of [John Michael Hall](https://github.com/jmh530). Contributors license their original dfft contributions under [BSD-3-Clause](LICENSE) to the extent they hold copyright in them. The extracted FFT kernel retains the CmdStanD contributors’ copyright notice.

The original CmdStanD bulk ESS commits used Phobos. The double-precision kernel came from the uncommitted `feature/tail-ess` worktree based on `77c4041`. The standalone extraction added natural ordering and inverse scaling.

The source archive includes the library, guides, tests and examples. Local benchmark studies and third-party FFT adapters are outside this distribution.
