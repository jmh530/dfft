// A 512 KiB result fits on a 1 MiB stack. A second full-sized temporary
// in the prepared transform used to overflow it, even in optimized builds.
import dfft;
import std.exception : enforce;

private enum n = 32_768;

// Keep the caller's input and final destination off the stack.
private struct Buffers
{
    Sample[n] input, output;
}

pragma(inline, false)
private void ordinary(ref const FftComplexPlan!double plan, ref Buffers buffers)
{
    buffers.output = plan.fft(buffers.input);
}

pragma(inline, false)
private void checked(ref const FftComplexPlan!double plan, ref Buffers buffers)
{
    auto result = plan.tryFft(buffers.input);
    enforce(result.status == FftStatus.success);
    buffers.output = result.value;
}

void main()
{
    auto buffers = new Buffers;
    auto plan = FftComplexPlan!double(n);
    buffers.input[] = Sample(1, 0);
    ordinary(plan, *buffers);
    enforce(buffers.output[0] == Sample(n, 0));
    buffers.input[] = Sample(2, 0);
    checked(plan, *buffers);
    enforce(buffers.output[0] == Sample(2 * n, 0));
}
