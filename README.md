# dfft

dfft computes one-dimensional fast Fourier transforms in D using only Phobos. It supports real and complex signals of any positive length, including prime lengths, provided the data and workspace fit in memory. Choose `float`, `double` or `real` for the precision of each component.

This guide covers the v0.3.0 API. [Upgrading from v0.2.0?](CHANGELOG.md#migrating-from-v020)

## Get started

Clone the repository and run the [basic example](examples/basic.d) with DMD.

```sh
git clone https://github.com/jmh530/dfft.git
cd dfft
dmd -i -Isource -run examples/basic.d
```

To use dfft in a DUB project, add `"dfft": "~>0.3.0"` to the `dependencies` object in your project's `dub.json`. For a local checkout next to your project, use `"dfft": {"path": "../dfft"}`.

## Transform a real signal

```d
import dfft;
import std.math : isClose;
import std.stdio : writeln;

void main() @safe
{
    double[4] x = [1, 2, 3, 4];
    auto bins = rfft(x[]);
    writeln(bins); // [10+0i, -2+2i, -2+0i]
    auto restored = irfft(bins, x.length);
    foreach (i, value; restored)
        assert(isClose(value, x[i], 1e-12, 1e-12));
}
```

The first bin is the sum of the samples. Keep the original sample count for `irfft` because both eight and nine samples produce five bins.

| Signal | Forward | Inverse | Bins for `n` samples |
| --- | --- | --- | --- |
| Real | `rfft(x)` | `irfft(bins, n)` | `n / 2 + 1` (integer division) |
| Complex | `fft(x)` | `ifft(bins)` | `n` |

All four calls preserve the input. The inverse divides by `n`, so you don't need to rescale the result. For double-precision signals, `Sample` is shorthand for `Complex!double`.

## Reuse a plan

For successive frames of the same length, create one `FftRealPlan` for real samples or an `FftComplexPlan` for complex samples. Reuse the output and scratch buffers to avoid allocating inside the loop. Read each result before the next call overwrites it.

```d
import dfft;

void main() @safe
{
    auto plan = FftRealPlan!double(5);
    auto bins = new Sample[plan.bins];
    auto scratch = new Sample[plan.forwardScratchLength];
    double[5][2] frames = [[1, 2, 3, 4, 5], [2, 4, 6, 8, 10]];
    immutable double[2] sums = [15, 30];
    foreach (i, ref frame; frames)
    {
        plan.rfftInto(frame, bins, scratch);
        assert(bins[0].re == sums[i]);
    }
}
```

## Guides and examples

| Task | Start here |
| --- | --- |
| Choose a transform, precision or result type | [Usage guide and function tables](docs/usage.md) |
| Reuse buffers or supply an allocator | [Storage guide](docs/storage.md) |
| Handle failures with exceptions or status codes | [Error handling](docs/errors.md) |
| Use Mir slices or reference-counted arrays | [Mir integration](docs/mir.md) |
| Plug in another FFT implementation | [External backends](docs/backends.md) |
| Analyze a signal or smooth a histogram | [Periodogram](examples/periodogram.d) · [Histogram smoothing](examples/smoothing.d) |

[Contributing and testing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [BSD 3-Clause license](LICENSE)
