# Decision log · 2026-12-13

1. Inventory. No project Git metadata. Preserve the CmdStanD notices, historical messages and CSV. Snapshot the original module under ignored build/baseline for timing. Both systems have matching LDC 1.43.0 and DMD 2.114.0.
2. Investigation. Keep eigen-d independent. Its matrix expression semantics, mixed radices and copyable caches solve a wider problem. Reuse test ideas and compare coefficients without translating MPL code. The Phobos issue and allocation proposal remain open. Check the retained posterior fixtures through the new interface.
3. Architecture. Keep FftPlan as the double alias. Use a typed complex plan, a separate packed real plan, and optional compile-time backend operations. Natural order and normalized inverse stay public defaults. Expose a paired unordered path only for capable kernels. Keep statistical logic downstream. Use caller slices and precondition checks. Compare before choosing further optimizations.
4. Native implementation complete. Reuse the existing DIF/DIT pair, compute one quadrant in double and fuse the four-point end stage. Keep exact-axis roots. A repeated multiplication probe showed long-transform drift. A simpler explicit swap improved the WSL bit-reversal pass. Keep natural-order operations as the default and expose the matched unordered pair for pointwise work.
5. Backend demonstration complete. Double KissFFT ran independently on prime, odd, composite and power-of-two data with its own D declarations and C object. It supports out-of-place complex operations. Use a separate opt-in package only after review. FFTW remains a local reference.
6. Validation complete. Windows and Ubuntu builds, dependency consumers, DIP1000, independent sums, allocation checks, external comparisons and posterior replay are recorded in [the study](../benchmarks/README.md). The seed-10 result agreed within 2.4e−13 relative. At 16,384 on Ubuntu, dfft forward took about 150 µs in the external comparison versus 64 µs for FFTW Estimate. Reusing a plan avoided all measured native D GC traffic. Strided gather and crossover results support keeping storage conversion and adaptive lag selection downstream.
7. Review. Checked ordinary imports from a new path-dependent package, Ddoc output, both README programs, copied/reassigned/moved plans, simultaneous independent buffers, invalid shapes in checked builds, and historical provenance. The original tests now exercise the no-permutation path as well as ordinary transforms. GDC compatibility and LDC sanitization results are separate from performance results. The initial review preceded Git initialization.

## After v0.1.0

8. Added GeneralPlan and automatic arbitrary-length dispatch for the one-off functions. The [general-length study](../benchmarks/general.md) supports keeping mixed-radix execution for products of 2, 3 and 5 and using a pre-scaled Bluestein filter otherwise. Existing power-of-two plan storage and behavior are preserved.

9. Use a dedicated GeneralRealPlan for repeated real transforms so GeneralPlan keeps its complex storage contract. Half-length packing improved even mixed-radix and Bluestein cases in the [real comparison](../benchmarks/general.md#packed-real-follow-up). Keep the full path for odd lengths. Scale large pairs before addition to avoid overflowing a representable average.

10. Shorten Bluestein convolutions using endpoint sharing and one optional radix-three stage. The [padding study](../benchmarks/padding.md) showed lower warm medians at every tested size where padding shrank. A general smooth convolution would require a second scratch array with the current mixed-radix engine. Defer other radices.

11. Split off factors of seven before entering the existing 2/3/5 recursion. This keeps the extra dispatch out of the smaller butterflies. The [radix-seven study](../benchmarks/seven.md) compares powers of seven and mixed lengths against Bluestein. Its inner convolution lengths remain unchanged.

12. In mixed-radix plans, handle factors of four after seven and before the 2/3/5 recursion. A separate loop avoids adding a branch inside the other butterflies. Each radix-four stage replaces two binary stages and writes the four bins in natural order. The [paired measurements](../benchmarks/four.md) include lengths with and without factors of seven.

13. Fuse pairs of power-of-two stages while retaining the four-point end stage and an optional binary stage at span eight. Combine odd differences before rotating them to avoid the first prototype’s Ubuntu float regression. The [stage study](../benchmarks/stages.md) covers both directions, packed real transforms, unordered products, Bluestein and posterior replay. Permutation cost remains significant at large sizes.

14. Use an in-place 8×8 transpose for bit reversal at lengths of 64 and above. Unroll only the inner loop. Retain the original counter for shorter buffers. The [paired study](../benchmarks/reorder.md) includes the unchanged unordered path as a control and updates external comparisons for arbitrary lengths.

15. Keep split-chain pairing downstream. The local DPosterior tree now has optional FFT storage. A [two-build comparison](../benchmarks/downstream.md) retained its estimator code and direct fallback. The dfft adapter improved all five trending diagnostic medians without increasing the workspace array payload.

16. Keep GC-backed plan constructors and add pointer-free storage layouts. A borrowed constructor allowed an @safe caller to return a stack-backed plan with the default compiler settings. Pass tables per call so layouts remain safe to copy, cache or return. Keep allocator choices outside dfft. The [storage measurements](../benchmarks/storage.md) compare initialization and repeated execution.

## Release scope and roadmap

- **0.2.0 native archive**. Include the convenience calls, native plans and layouts for arbitrary lengths. The [design and extension contract](design.md), [CmdStanD history](cmdstand-messages.txt), [performance studies](../benchmarks/README.md), [storage measurements](../benchmarks/storage.md), [paired autocovariance](../benchmarks/lags.d) and [licensing review](licensing.md) stay in the checkout. Git archive excludes the benchmark and notes directories. This does not filter a clone or a publication of the repository itself.
- **0.1.0 local tag**. Includes source, tests, examples, license and native documentation for contiguous power-of-two float/double complex and real transforms. Support the convenience calls and native plans. Mark the backend protocol and unordered operations provisional. Keep the local comparison sources and all third-party checkouts out of a published artifact pending the [licensing review](licensing.md).
- **Next investigations**. Measure the paired stages and tiled layouts on other machines and add more platform CI. Benchmark an optional Mir gather adapter before committing to public stride semantics. Consider batch and multidimensional APIs after the one-dimensional workspace contract settles.
- **Maintainer decisions**. Choose the publication name and repository, decide whether to stabilize the backend protocol and whether to distribute any backend or linked comparison. No system installation or downstream dependency change is needed. Retain the earlier draft messages as historical records, not as existing dfft commits.

### Build the native archive

From the reviewed 0.2.0 commit, run the following command with an existing `build` directory.

```sh
git archive --format=zip --prefix=dfft-0.2.0/ --output=build/dfft-0.2.0.zip HEAD
```

Check the extracted root for exactly `source/`, `tests/`, `examples/`, `dub.json`, `README.md`, `CHANGELOG.md` and `LICENSE`. Verify local Markdown links, run the README regression command in the extracted directory and build a sibling DUB consumer against that directory in release mode.
