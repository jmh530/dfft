# Optional dfft acceleration in DPosterior

[Prototype generator](opt_in.py) · [Consumer](consumer.d) · [Timing study](splits.md)

Use an explicit DUB configuration for the FFT implementation and keep DPosterior's existing per-workspace choice of whether to allocate FFT storage. This is a local experiment against DPosterior `74f7aeb` and dfft `2bb7753`. The configuration exists only in the generated copy.

## Consumer contract

The default consumer still needs just DPosterior. An application with both packages checked out next to it can select the prototype using these lines in its dub.sdl.

```sdl
dependency "dposterior" path="../dposterior"
dependency "dfft" path="../dfft"
subConfiguration "dposterior" "dfft"
```

The application still passes `McmcWorkspace(draws, iterations)` to the same diagnostics or summary functions. Omitting the second argument retains direct lag sums. An undersized FFT buffer also leaves the direct path available. The DUB choice applies to the entire build. It does not select a different implementation for each individual workspace.

The prototype appends the following configurations to DPosterior's manifest.

```sdl
configuration "library" {
}
configuration "dfft" {
    dependency "dfft" version="*" optional=true
    versions "DPosteriorDfft"
}
```

With DUB 1.42.0, a required dependency in the second configuration still caused offline resolution to fail for a default consumer when dfft was unavailable. Marking the dependency optional lets the default build resolve alone. The application supplies dfft explicitly when selecting the accelerated configuration. The wildcard accommodates unpublished path packages. Choose a compatible release range before publishing. Selecting the configuration without supplying dfft is unsupported.

## Implementation

The prototype edits only a disposable copy of the manifest and internal spectrum module. It retains the native implementation and all three existing array fields. For a power-of-two length, the dfft complex specification needs exactly the existing half-length root table and no scratch. The constructor initializes the table once. Each autocovariance calculation reconstructs a pointer-free specification, combines two splits per complex forward transform and uses a normalized inverse in natural order. The final sum is divided by the retained draw count. An unpaired last trace gets a zero imaginary component.

The [timing study](splits.md) used a cached plan and a call counter. This prototype uses caller-owned coefficients to preserve workspace layout. Its end-to-end speed has not been measured. The next performance check should compare this exact implementation with pairing in DPosterior's own kernel.

## Verification

Run from the dfft root with the absolute compiler paths in D and L. Pass `--posterior` to override the default sibling checkout. The script creates a fresh directory under `build`, prints its location and keeps the generated packages there for inspection. Each run has its own DUB cache and skips registry access. It builds the default consumer before creating the dfft package copy.

```powershell
python benchmarks/opt_in.py --compiler $D --coverage
python benchmarks/opt_in.py --compiler $L
```

Windows x64 with DMD 2.114.0 in debug coverage mode and LDC 1.43.0 in release mode passed all three consumers. DMD coverage counts below include calls made by summaries and individual diagnostics.

| Consumer | dfft dependency | Selected configuration | Workspace bytes | dfft forward / inverse |
| --- | --- | --- | ---: | ---: |
| Default | Absent | library | 80 | 0 / 0 |
| Coexistence | Present | library | 80 | 0 / 0 |
| Accelerated | Present | dfft | 80 | 44 / 11 |

Each consumer compares bulk and tail ESS from summaries and mean ESS from direct diagnostic calls against direct lag sums at 2,048 and 2,049 draws per chain. It checks the known bulk ESS value for the even case and exercises an undersized FFT workspace. The comparison function compiles as `@safe pure nothrow @nogc`. The workspace byte count excludes backing arrays.

From the generated DPosterior directory the following additional checks passed with DMD. DUB ran nine default modules. The explicit accelerated build ran ten modules including dfft.

```powershell
dub test --skip-registry=all --compiler="$D"
& $D -unittest -main -i -Isource "-I../dfft/source" -version=DPosteriorDfft -preview=dip1000 -run source/posterior/package.d
```
