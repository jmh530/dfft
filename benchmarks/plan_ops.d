/++
Prepared FFTs using uniform function call syntax. Import plan_ops for
both one-off and prepared calls. Add plan_rc for reference counting.
The plan stores coefficients for N samples. The optional scratch buffer
contains no tables. Callers retain ownership of every supplied buffer.
Default calls throw on invalid lengths. Allocator errors propagate.
---
import plan_ops;
import dfft : Sample;
enum spec = FftRealPlan!double.requirements(8);
auto plan = prepareFft(spec);
double[8] x = [1, 2, 3, 4, 5, 6, 7, 8];
Sample[spec.bins] bins;
Sample[spec.scratchLength] work;
bool ok = plan.rfftInto(x, bins, work);
if (ok) ok = plan.irfftInto(bins, x, work);
---
+/
module plan_ops;

public import prepare : FftComplexPlan, FftRealPlan, FftComplexSpec, FftRealSpec, prepareFft;
public import complex_storage : fftWorkspaceLength;
public import real_storage : rfftWorkspaceLength, irfftWorkspaceLength;
static import static_fft, complex_storage, real_storage;
import dfft : RealLayout, ComplexLayout, ComplexPlan, RealPlan, GeneralPlan, GeneralRealPlan;
import fft_borrow : borrow;
import fft_allocation : allocateTransform;
import std.array : overlap;
import std.complex : Complex;
import std.traits : isStaticArray, Unqual;
import std.exception : enforce;

private template Scalar(P)
{
    static if (is(P == GeneralPlan!T, T) || is(P == GeneralRealPlan!T, T) ||
               is(P == RealPlan!T, T) || is(P == ComplexPlan!(T, B), T, B))
        alias Scalar = T;
    else static if (is(typeof(P.init.spec)))
    {
        static if (is(Unqual!(typeof(P.init.spec)) == RealLayout!T, T) ||
                   is(Unqual!(typeof(P.init.spec)) == ComplexLayout!T, T))
            alias Scalar = T;
    }
}

private struct AutomaticScratch {}

// The real and complex arguments can describe overlapping bytes even
// though their element types differ. CTFE cannot reinterpret these slices.
private bool overlaps(A, B)(scope const(A)[] a, scope const(B)[] b)
    @safe pure nothrow @nogc
{
    if (!a.length || !b.length) return false;
    static if (is(A == B)) return overlap(a, b).length != 0;
    else
    {
        if (__ctfe) return false;
        return overlap(cast(const(ubyte)[]) a, cast(const(ubyte)[]) b).length != 0;
    }
}

// Shared implementation for the four operation names and the optional RC policy.
template PlanOperation(bool realInput, bool inverse)
{
    private template accepts(P)
    {
        static if (!is(Scalar!P)) enum accepts = false;
        else static if (is(P == GeneralPlan!(Scalar!P))) enum accepts = true;
        else static if (!is(typeof(P.init.spec)))
        {
            static if (realInput)
                enum accepts = is(P == RealPlan!(Scalar!P)) || is(P == GeneralRealPlan!(Scalar!P));
            else
                enum accepts = is(P == ComplexPlan!(Scalar!P));
        }
        else static if (realInput)
            enum accepts = is(Unqual!(typeof(P.init.spec)) == RealLayout!T, T);
        else
            enum accepts = is(Unqual!(typeof(P.init.spec)) == ComplexLayout!T, T);
    }

    private alias Z(P) = Complex!(Scalar!P);
    private enum noScratch(P) = is(P == ComplexPlan!(Scalar!P)) ||
        (!inverse && is(P == RealPlan!(Scalar!P)));
    static if (realInput && !inverse) private alias Input(P) = Scalar!P;
    else private alias Input(P) = Z!P;
    static if (realInput && inverse) private alias Output(P) = Scalar!P;
    else private alias Output(P) = Z!P;

    private size_t scratch(P)(ref const P plan) @safe pure nothrow @nogc
    {
        static if (is(typeof(plan.spec)))
        {
            static if (inverse) return plan.spec.scratchLength;
            else return plan.spec.forwardScratchLength;
        }
        else static if (realInput && is(P == GeneralPlan!(Scalar!P)))
            return plan.realScratchLength;
        else static if (noScratch!P) return 0;
        else static if (realInput && !inverse) return plan.forwardScratchLength;
        else return plan.scratchLength;
    }

    private size_t resultLength(P)(ref const P plan, size_t length) @safe pure nothrow @nogc
    {
        static if (is(typeof(plan.spec))) const n = plan.spec.length;
        else const n = plan.length;
        if (!n) return 0;
        static if (!realInput) return length == n ? n : 0;
        else static if (inverse) return length == n / 2 + 1 ? n : 0;
        else return length == n ? n / 2 + 1 : 0;
    }

    private bool run(P)(ref const P plan, scope const(Input!P)[] input,
        scope Output!P[] output, scope Z!P[] work) @safe pure nothrow @nogc
    {
        if (!output.length || output.length != resultLength(plan, input.length)
            || work.length < scratch(plan)) return false;
        if (overlaps(input, work) || overlaps(output, work)) return false;
        static if (realInput)
        {
            if (overlaps(input, output)) return false;
            static if (inverse)
            {
                static if (is(P == GeneralPlan!(Scalar!P))) plan.inverseReal(input, output, work);
                else plan.inverse(input, output, work);
            }
            else
            {
                static if (is(P == GeneralPlan!(Scalar!P))) plan.forwardReal(input, output, work);
                else static if (is(P == RealPlan!(Scalar!P))) plan.forward(input, output);
                else plan.forward(input, output, work);
            }
        }
        else
        {
            const inPlace = input.ptr == output.ptr;
            if (!inPlace && overlaps(input, output)) return false;
            static if (is(P == ComplexPlan!(Scalar!P)))
            {
                static if (inverse)
                {
                    if (inPlace) plan.inverse(output);
                    else plan.inverse(input, output);
                }
                else
                {
                    if (inPlace) plan.forward(output);
                    else plan.forward(input, output);
                }
            }
            else
            {
                if (!inPlace) output[] = input[];
                static if (inverse) plan.inverse(output, work);
                else plan.forward(output, work);
            }
        }
        return true;
    }

    /++ Params:
            P, A, B, W = Inferred plan and contiguous buffer types.
            plan = Prepared plan for N samples, borrowed without copying.
            input = N values, or N / 2 + 1 bins for real inversion.
            output = N values, or N / 2 + 1 bins for real forward.
                Disjoint from input except for exact complex in-place use.
            work = Disjoint complex scratch. Use realScratchLength for real
                calls on GeneralPlan. Otherwise use the plan's scratchLength
                or forwardScratchLength where available. Native ComplexPlan
                and RealPlan forward need none. Omit to allow GC scratch.
        Returns: True after writing unscaled bins or normalized samples.
            Invalid plan, shape, overlap or short scratch returns false without writing.
            Supplying work makes the call allocation-free.
    +/
    bool into(P, A, B, W = AutomaticScratch)(ref const P plan, scope auto ref A input,
        scope auto ref B output, scope auto ref W work = W.init) @safe pure nothrow
        if (accepts!P)
    {
        static if (is(W == typeof(null)) || (is(W == AutomaticScratch) && noScratch!P))
            return run!P(plan, borrow(input), borrow(output), null);
        else static if (is(W == AutomaticScratch))
        {
            if (!borrow(output).length ||
                resultLength(plan, borrow(input).length) != borrow(output).length) return false;
            const count = scratch(plan);
            return run!P(plan, borrow(input), borrow(output), count ? new Z!P[count] : null);
        }
        else return run!P(plan, borrow(input), borrow(output), borrow(work));
    }

    /++ Params:
            P, A = Inferred prepared plan and contiguous input types.
            plan = Prepared plan for N samples.
            input = N values, or N / 2 + 1 bins for real inversion. Preserved.
        Returns: N normalized samples or unscaled bins (N / 2 + 1 for real
            forward). A fixed input gives a fixed result except for real
            inversion. Other results and nonempty scratch use GC storage.
        Throws: Exception for an invalid plan or input length.
    +/
    auto result(P, A)(ref const P plan, scope auto ref A input) @safe
        if (accepts!P)
    {
        const length = resultLength(plan, borrow(input).length);
        enforce(length, "Invalid plan or FFT input length");
        static if (isStaticArray!A && !(realInput && inverse))
        {
            enum n = A.length;
            Output!P[realInput ? n / 2 + 1 : n] output;
        }
        else auto output = new Output!P[length];
        enforce(into(plan, input, output), "Invalid FFT buffers");
        return output;
    }

    /++ Params:
            P, Alloc, A = Inferred prepared plan, allocator and input types.
            plan = Prepared plan for N samples.
            allocator = Phobos allocator for the result and nonempty scratch.
            input = N values, or N / 2 + 1 bins for real inversion. Preserved.
        Returns: Native slice of N normalized samples or unscaled bins
            (N / 2 + 1 for real forward). Dispose with allocator. Invalid
            shapes or short allocations return null.
        Throws: Propagates allocator errors.
    +/
    auto make(P, Alloc, A)(ref const P plan, ref Alloc allocator, scope auto ref A input)
        if (accepts!P)
    {
        alias I = Input!P;
        alias O = Output!P;
        const length = resultLength(plan, borrow(input).length);
        if (!length) return cast(O[]) null;
        bool execute(scope const(I)[] x, scope O[] y, scope Z!P[] w)
        {
            return run!P(plan, x, y, w);
        }
        return allocateTransform!(execute, Scalar!P, I, O)(allocator, borrow(input), length, scratch(plan));
    }

    // The optional module supplies the RC owner template.
    template counted(alias Owner)
    {
        /++ Params:
                Owner = RCArray template supplied by plan_rc.
                P, A = Inferred prepared plan and contiguous input types.
                plan = Prepared plan for N samples.
                input = N values, or N / 2 + 1 bins for real inversion. Preserved.
            Returns: N normalized samples or unscaled bins (N / 2 + 1 for real
                forward) as an RCArray or an RC slice for vector input.
                Invalid shapes return an empty owner. Scratch is also RC.
            Throws: Propagates RC allocation errors.
        +/
        auto counted(P, A)(ref const P plan, scope auto ref A input) @safe @nogc
            if (accepts!P)
        {
            const length = resultLength(plan, borrow(input).length);
            auto output = Owner!(Output!P)(length);
            if (length)
            {
                auto work = Owner!(Z!P)(scratch(plan));
                const ok = run!P(plan, borrow(input), output[], work[]);
                assert(ok);
            }
            static if (is(typeof(A.N))) return output.asSlice;
            else return output;
        }
    }
}

alias fft = static_fft.fft;
/// $(D plan.fft(x)) transforms N complex samples into N complex bins.
/// Static arrays give static results. Other inputs give native dynamic arrays.
alias fft = PlanOperation!(false, false).result;
alias fftInto = complex_storage.fftInto;
/// $(D plan.fftInto(x, y, work)) writes N complex bins into y.
/// Supply separate forward scratch or omit work to allow GC scratch.
/// Identical input and output are allowed. Invalid lengths return false before writing.
alias fftInto = PlanOperation!(false, false).into;
alias makeFft = complex_storage.makeFft;
/// $(D plan.makeFft(allocator, x)) returns N complex bins in a native slice.
/// Dispose it with allocator. Invalid lengths and short allocations return null.
alias makeFft = PlanOperation!(false, false).make;

alias ifft = static_fft.ifft;
/// $(D plan.ifft(x)) transforms N complex bins into N normalized complex samples.
/// Static arrays give static results. Other inputs give native dynamic arrays.
alias ifft = PlanOperation!(false, true).result;
alias ifftInto = complex_storage.ifftInto;
/// $(D plan.ifftInto(x, y, work)) writes N normalized complex samples into y.
/// Supply separate inverse scratch or omit work to allow GC scratch.
/// Identical input and output are allowed. Invalid lengths return false before writing.
alias ifftInto = PlanOperation!(false, true).into;
alias makeIfft = complex_storage.makeIfft;
/// $(D plan.makeIfft(allocator, x)) returns N normalized complex samples in a native slice.
/// Dispose it with allocator. Invalid lengths and short allocations return null.
alias makeIfft = PlanOperation!(false, true).make;

alias rfft = static_fft.rfft;
/// $(D plan.rfft(x)) transforms N real samples into N / 2 + 1 complex bins.
/// Static arrays give static results. Other inputs give native dynamic arrays.
alias rfft = PlanOperation!(true, false).result;
alias rfftInto = real_storage.rfftInto;
/// $(D plan.rfftInto(x, y, work)) writes N / 2 + 1 complex bins into y.
/// Supply separate forward scratch or omit work to allow GC scratch.
/// Keep input and output disjoint. Invalid lengths return false before writing.
alias rfftInto = PlanOperation!(true, false).into;
alias makeRfft = real_storage.makeRfft;
/// $(D plan.makeRfft(allocator, x)) returns N / 2 + 1 complex bins in a native slice.
/// Dispose it with allocator. Invalid lengths and short allocations return null.
alias makeRfft = PlanOperation!(true, false).make;

alias irfft = static_fft.irfft;
/// $(D plan.irfft(x)) transforms N / 2 + 1 complex bins into N normalized real samples.
/// The plan supplies N. The result is a native dynamic array.
alias irfft = PlanOperation!(true, true).result;
alias irfftInto = real_storage.irfftInto;
/// $(D plan.irfftInto(x, y, work)) writes N normalized real samples into y.
/// Supply separate inverse scratch or omit work to allow GC scratch.
/// Keep input and output disjoint. Invalid lengths return false before writing.
alias irfftInto = PlanOperation!(true, true).into;
alias makeIrfft = real_storage.makeIrfft;
/// $(D plan.makeIrfft(allocator, x)) returns N normalized real samples in a native slice.
/// Dispose it with allocator. Invalid lengths and short allocations return null.
alias makeIrfft = PlanOperation!(true, true).make;
