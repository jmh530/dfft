# External FFT backends

[Back to dfft](../README.md) · [Implement a kernel](#implement-a-kernel)

Both `FftRealPlan` and `FftComplexPlan` support external FFT implementations that return bins in natural frequency order. Your application supplies the kernel and links any libraries it uses. The optional [unordered operations](usage.md#experimental-unordered-transforms) remain experimental.

Select a complex kernel with the second template argument of either plan. The [runnable example](../examples/backend.d) implements a small direct DFT and compares it with the native FFT. With its `Direct` kernel, `FftComplexPlan!(double, Direct)(8)` and `FftRealPlan!(double, Direct)(8)` support the same prepared calls as native plans. Multiple kernel types can coexist. One-off transforms and plans without a backend argument always use the native algorithms.

Use `Plan.supports(n)` before construction or check `Plan.tryCreate(n).status`. Check `Plan.inPlace` on complex plans before reusing the same input and output. An out-of-place kernel rejects identical buffers with `FftStatus.overlap`. Partial overlap is always invalid. The checks run in release builds.

| Prepared transform | Caller scratch in complex elements |
| --- | --- |
| External complex FFT or inverse | Zero. The kernel manages its own internal storage. |
| Real FFT or inverse through either external plan | N for an in-place kernel, otherwise 2 × N |

The real adapter uses a full-length complex transform and returns the same half spectrum as the native real plan. Query `scratchLength` on a real plan or `realScratchLength` on a complex plan. External backends manage their own coefficients. Only native plans expose `requirements` and `spec` or let you supply tables through `prepareFft`.

## Implement a kernel

This minimal kernel supports exactly two complex samples. At length two, the unscaled forward and inverse sums are identical. The plan divides the inverse by two. The kernel requires separate input and output buffers.

```d
import dfft;

struct TwoPoint
{
    enum inPlace = false;

    static bool supports(size_t n) @safe pure nothrow @nogc
    {
        return n == 2;
    }

    this(size_t n) @safe pure nothrow @nogc
    {
        assert(supports(n));
    }

    void execute(bool inverse)(scope const(Sample)[] input, scope Sample[] output)
        const @safe pure nothrow @nogc
    {
        output[0] = input[0] + input[1];
        output[1] = input[0] - input[1];
    }
}

void main() @safe
{
    auto plan = FftComplexPlan!(double, TwoPoint)(2);
    Sample[2] x = [Sample(3, 0), Sample(1, 0)];
    auto bins = plan.fft(x);
    assert(bins[0] == Sample(4, 0) && bins[1] == Sample(2, 0));
    assert(plan.ifft(bins) == x);
}
```

### Kernel contract

Choose a kernel that supports the plan's scalar type. For `real`, verify that the external library's precision, storage size and alignment match the D type before passing buffers across a language boundary.

Provide a type with the following members for `Z = Complex!T`.

- `static bool supports(size_t n) @safe pure nothrow @nogc` and a constructor taking a supported positive length.
- `enum inPlace` indicating whether the kernel accepts identical input and output.
- `void execute(bool inverse)(scope const(Z)[] input, scope Z[] output) const`. Compute unscaled sums in natural order with a negative exponent for forward and a positive exponent for inverse. Preserve disjoint input. The adapter applies inverse scaling once.
- Optionally, `void unordered(bool inverse)(scope Z[] buffer) const` for a matched pair of unscaled transforms in a private bin order.

### Error handling

The kernel borrows both length-N slices only for the duration of the call. Returning normally means the transform succeeded. Check foreign status codes inside the kernel and throw on failure. dfft rejects non-void execution methods at compile time. A `try` call reports dfft validation failures before execution. Backend exceptions propagate. For complex transforms, the kernel may have partially overwritten the caller's destination. For real transforms, it writes to scratch. The adapter copies the result to the destination only after the kernel succeeds.

### Storage and ownership

The constructor receives only the length. To set a thread count or another planning option at compile time, make it a template argument of your kernel. Internal workspace belongs to the kernel, which may allocate during execution. Caller scratch for the real adapter holds complex samples and bins. Only share a plan across threads if the kernel supports concurrent execution.

Plan construction and `tryCreate` initialize the kernel directly. A kernel owning a unique handle can disable copying and assignment. On success, `result.orThrow()` transfers a move-only plan and resets the status. It copies a copyable plan, so a kernel with an `@system` copy operation makes that call `@system` too. Use `result.value` directly after checking the status to avoid a copy.

The kernel must release its resources across supported copies and moves and clean up partial allocations if setup throws. Execution attributes such as `@safe`, `pure`, `nothrow` and `@nogc` depend on the kernel.

The lower-level `dfft.backend.BackendPlan` adapter remains independently usable with its `forward` and `inverse` interface. Its buffer preconditions use D contracts. Use the two-plan API for validation in release builds.
