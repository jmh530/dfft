# Static array results for one-off transforms

The [experimental overloads](static_fft.d) use the released caller-storage layouts. They require only dfft and Phobos. Import `static_fft` for the combined overload set. Importing both `dfft` and `static_fft` in full can cause conflicting symbols. Selectively import any other dfft names you need.

```d
import static_fft;
import std.complex : Complex;
import std.math : abs;

void main() @safe pure nothrow @nogc
{
    double[8] signal = [1, 2, 3, 4, 5, 6, 7, 8];
    auto bins = rfft(signal);
    static assert(is(typeof(bins) == Complex!double[5]));
    auto back = irfft!(signal.length)(bins);
    static assert(is(typeof(back) == double[8]));
    foreach (i, x; back) assert(abs(x - signal[i]) < 1e-12);
}
```

Eight and nine real samples both produce five bins. The inverse needs the original length. Passing it at runtime with `irfft(bins, n)` returns a dynamic array. A static inverse rejects an inconsistent bin count at compile time, but cannot detect a choice of the wrong parity with the same bin count.

For complex data, `fft` and the released spelling `inverseFft` preserve the static length in both directions. All four functions preserve their inputs.

## Allocation and compatibility

The result is a value with inline elements. Each call computes the requirements at compile time and initializes its coefficients at runtime. The prototype keeps up to 32 KiB of tables and scratch inline. Above that experimental budget it requests one GC array and splits it into disjoint table and scratch regions. The budget excludes inputs, results, compiler temporaries and call frames. Very large static results can still exhaust stack space.

Adding these overloads changes the inferred type for named static arrays and array literals. A static result is copied on assignment and slicing it borrows its storage. Use `rfft(signal[])` to request the released dynamic behavior. This compatibility decision and the temporary storage budget remain experimental.

## Measured real transform storage

All sizes are bytes. Payload means tables plus scratch for one call. The GC columns show the change in `GC.allocatedInCurrentThread` during each call, including allocator rounding. These figures are from optimized Windows x64 builds with DMD 2.114.0 and LDC 1.43.0.

| Input | Forward payload | Inverse payload | Forward GC | Inverse GC |
| --- | ---: | ---: | ---: | ---: |
| float[511] | 28,656 | 28,656 | 0 | 0 |
| double[511] | 57,312 | 57,312 | 57,344 | 57,344 |
| double[512] | 4,096 | 8,192 | 0 | 0 |
| double[513] | 57,376 | 57,376 | 61,440 | 61,440 |
| double[2048] | 16,384 | 32,768 | 0 | 0 |
| double[4096] | 32,768 | 65,536 | 0 | 69,632 |
| double[8192] | 65,536 | 131,072 | 69,632 | 135,168 |

Use the actual byte requirement to choose storage. At length 512 the real transform packs pairs and runs a power-of-two FFT. The neighboring odd lengths need substantially more storage. At length 4,096 the forward call fits exactly, while inversion adds 2,048 complex scratch elements. Switching from two GC requests to one reduced the measured DMD allocation for that inverse from 73,728 to 69,632 bytes.

For predictable storage or repeated calls, use the caller-buffer layout or a [prepared plan](prepare.md). This example accepts caller storage for the same 511-sample transform that uses GC storage above. The caller can initialize the tables once and reuse them for multiple signals.

```d
import dfft : GeneralRealPlan, Sample;
import std.math : abs;

enum spec = GeneralRealPlan!double.requirements(511);

void main() @safe pure nothrow @nogc
{
    Sample[spec.tableLength] tables;
    Sample[spec.scratchLength] work;
    Sample[spec.bins] bins;
    double[spec.length] signal;
    spec.initialize(tables[]);
    foreach (j; 0 .. 3)
    {
        signal[] = 0;
        signal[j] = 1;
        spec.forward(tables[], signal[], bins[], work[]);
        spec.inverse(tables[], bins[], signal[], work[]);
        foreach (i, x; signal) assert(abs(x - double(i == j)) < 1e-12);
    }
}
```

Here the caller deliberately puts the entire workspace on the stack. Slices of an existing arena or other suitably sized memory work with the same layout calls.

## Reproduce

Run the [checks](static_fft_check.d) from the repository root with assertions enabled. Run the module unittests separately from the measurement driver. Omit the version flag to skip printing the measurements.

```sh
dmd -unittest -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/static_fft_check.d
ldc2 -unittest -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/static_fft_check.d
dmd -O -version=ReportWorkspace -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/static_fft_check.d
ldc2 -O -d-version=ReportWorkspace -preview=dip1000 -i -Isource -Ibenchmarks -run benchmarks/static_fft_check.d
```
