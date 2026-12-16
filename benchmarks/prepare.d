// Experimental consumer module, deliberately independent of Mir and allocators.
module prepare;

import dfft : ComplexLayout, RealLayout, GeneralPlan, GeneralRealPlan;
import fft_borrow : borrow;
import std.complex : Complex;
import std.traits : Unqual, isDynamicArray;

/// Pointer-free size and caller-storage descriptors for float or double.
alias FftRealSpec(T) = RealLayout!T;
/// ditto
alias FftComplexSpec(T) = ComplexLayout!T;

/// Prepared real transform. T is float or double. Owner follows prepareFft.
alias FftRealPlan(T, alias Owner = void) = typeof(prepareFft!Owner(FftRealSpec!T.init));
/// Prepared complex transform. T is float or double. Owner follows prepareFft.
alias FftComplexPlan(T, alias Owner = void) = typeof(prepareFft!Owner(FftComplexSpec!T.init));

private template ScalarOf(S)
{
    static if (is(S == RealLayout!T, T) || is(S == ComplexLayout!T, T))
        alias ScalarOf = T;
    else static assert(false, "Expected a native FFT layout");
}

// A table owner must provide the same backing storage for mutable setup
// and const execution. Construct it here so no existing slice is captured.
private struct Prepared(S, Owner, alias Factory = void)
{
    private alias Scalar = ScalarOf!S;
    private alias Z = Complex!Scalar;

    private S description;
    static if (is(Owner == void)) private Z[] tables;
    else private Owner tables;

    @disable this();

    /++ Params:
            length = Requested number of samples.
        Returns: Allocation-free specification. Its length is zero if unsupported.
    +/
    static S requirements(size_t length) @safe pure nothrow @nogc
    {
        static if (is(S == RealLayout!Scalar))
            return GeneralRealPlan!Scalar.requirements(length);
        else
            return GeneralPlan!Scalar.requirements(length);
    }

    /++ Params:
            length = Requested number of samples.
        Returns: A plan with initialized tables. Check spec.length for zero
            after an unsupported request or short allocation.
        Throws: Propagates owner construction errors.
    +/
    this(size_t length)
    {
        this(requirements(length));
    }

    private this(S spec)
    {
        if (!spec.length) return;
        static if (is(Owner == void))
            tables = new Z[spec.tableLength];
        else static if (__traits(isTemplate, Factory))
            tables = Factory!Z(spec.tableLength);
        else
            tables = Owner(spec.tableLength);
        scope Z[] data = borrow(tables);
        if (data.length < spec.tableLength) return;
        spec.initialize(data);
        description = spec;
    }

    /++ Returns: A pointer-free copy of the layout. A zero length signals
        invalid input or insufficient storage. Check before execution.
    +/
    @property S spec() const @safe pure nothrow @nogc
    {
        return description;
    }

    // Use typed slices here. Variadic by-value forwarding would silently
    // copy static array destinations before the layout sees them.
    static if (is(S == RealLayout!Scalar))
    {
        /++ Params:
                input = Exactly spec.length real samples, preserved.
                bins = Exactly spec.bins disjoint complex outputs.
                work = Separate scratch of at least spec.forwardScratchLength
                    elements, optional when zero.
            Returns: No value. Writes the unscaled half spectrum into bins.
                Requires a valid plan.
        +/
        void forward(scope const(Scalar)[] input, scope Z[] bins, scope Z[] work = null)
            const @safe pure nothrow @nogc
        {
            description.forward(borrow(tables), input, bins, work);
        }

        /++ Accepts contiguous vectors alongside native arrays for a valid plan.
            Params:
                A, B, W = Inferred buffer types. W defaults to Z[].
                input = Vector of spec.length real samples, preserved.
                bins = Disjoint vector receiving spec.bins complex outputs.
                work = Separate complex scratch of at least spec.forwardScratchLength
                    elements, optional when zero.
            Returns: No value. Writes through bins.
        +/
        void forward(A, B, W = Z[])(scope auto ref A input, scope auto ref B bins,
            scope auto ref W work = W.init) const @safe pure nothrow @nogc
            if (is(A == struct) || is(B == struct) || is(W == struct))
        {
            forward(borrow(input), borrow(bins), borrow(work));
        }

        /++ Params:
                bins = Exactly spec.bins complex inputs, preserved.
                output = Exactly spec.length disjoint real outputs.
                work = Separate scratch of at least spec.scratchLength
                    elements, optional when zero.
            Returns: No value. Writes normalized samples into output.
                Requires a valid plan.
        +/
        void inverse(scope const(Z)[] bins, scope Scalar[] output, scope Z[] work = null)
            const @safe pure nothrow @nogc
        {
            description.inverse(borrow(tables), bins, output, work);
        }

        /++ Accepts contiguous vectors alongside native arrays for a valid plan.
            Params:
                A, B, W = Inferred buffer types. W defaults to Z[].
                bins = Vector of spec.bins complex inputs, preserved.
                output = Disjoint vector receiving spec.length normalized samples.
                work = Separate complex scratch of at least spec.scratchLength
                    elements, optional when zero.
            Returns: No value. Writes through output.
        +/
        void inverse(A, B, W = Z[])(scope auto ref A bins, scope auto ref B output,
            scope auto ref W work = W.init) const @safe pure nothrow @nogc
            if (is(A == struct) || is(B == struct) || is(W == struct))
        {
            inverse(borrow(bins), borrow(output), borrow(work));
        }
    }
    else
    {
        /++ Params:
                buffer = Exactly spec.length complex samples, overwritten.
                work = Separate scratch of at least spec.scratchLength
                    elements, optional when zero.
            Returns: No value. Writes the full unscaled spectrum in place.
                Requires a valid plan.
        +/
        void forward(scope Z[] buffer, scope Z[] work = null)
            const @safe pure nothrow @nogc
        {
            description.forward(borrow(tables), buffer, work);
        }

        /++ Accepts contiguous vectors alongside native arrays for a valid plan.
            Params:
                A, W = Inferred buffer types. W defaults to Z[].
                data = Vector of spec.length complex values overwritten with the spectrum.
                work = Separate complex scratch of at least spec.scratchLength
                    elements, optional when zero.
            Returns: No value. Writes through data.
        +/
        void forward(A, W = Z[])(scope auto ref A data,
            scope auto ref W work = W.init) const @safe pure nothrow @nogc
            if (is(A == struct) || is(W == struct))
        {
            forward(borrow(data), borrow(work));
        }

        /++ Params:
                buffer = Exactly spec.length complex bins, overwritten.
                work = Separate scratch of at least spec.scratchLength
                    elements, optional when zero.
            Returns: No value. Writes normalized samples in place.
                Requires a valid plan.
        +/
        void inverse(scope Z[] buffer, scope Z[] work = null)
            const @safe pure nothrow @nogc
        {
            description.inverse(borrow(tables), buffer, work);
        }

        /++ Accepts contiguous vectors alongside native arrays for a valid plan.
            Params:
                A, W = Inferred buffer types. W defaults to Z[].
                data = Vector of spec.length complex values overwritten with normalized samples.
                work = Separate complex scratch of at least spec.scratchLength
                    elements, optional when zero.
            Returns: No value. Writes through data.
        +/
        void inverse(A, W = Z[])(scope auto ref A data,
            scope auto ref W work = W.init) const @safe pure nothrow @nogc
            if (is(A == struct) || is(W == struct))
        {
            inverse(borrow(data), borrow(work));
        }
    }
}

/++
Params:
    Owner = Storage type, type template, factory template or void (default GC array).
        For both real and complex transforms of precision T, a template
        receives Complex!T. The constructor or factory takes a complex
        element count. The owner must keep storage alive across moves and
        supported copies and expose mutable and const native slices via
        owner[] or a contiguous vector's owner.lightScope.field.
        Never use a borrowing adapter.
    S = Inferred native RealLayout or ComplexLayout for float or double.
    spec = Transform requirements, including the requested length.
Returns: A prepared value containing the specification and initialized
    storage. Check result.spec.length before use. It is zero for an
    invalid spec or a short allocation. Zero table elements can be valid.
Throws: Propagates owner construction errors.
+/
auto prepareFft(alias Owner = void, S)(S spec)
    if (is(Owner) || __traits(isTemplate, Owner))
{
    alias Layout = Unqual!S;
    alias Z = Complex!(ScalarOf!Layout);
    static if (__traits(isTemplate, Owner) && !is(Owner!Z))
    {
        alias Storage = typeof(Owner!Z(spec.tableLength));
        static assert(!isDynamicArray!Storage, "Expected an owning container");
        return Prepared!(Layout, Storage, Owner)(spec);
    }
    else static if (__traits(isTemplate, Owner))
    {
        alias Storage = Owner!Z;
        return Prepared!(Layout, Storage)(spec);
    }
    else
        return Prepared!(Layout, Owner)(spec);
}


// A result has a nonzero exact length. Scratch always comes from the caller.
private auto allocateResult(T, alias Result)(size_t count)
{
    static if (is(Result == void) || is(Result == T[]))
        return new T[count];
    else static if (__traits(isTemplate, Result))
        return Result!T(count);
    else
        return Result(count);
}

private auto transformResult(bool inverse, alias Result, S, Owner, alias Factory, A, W)(
    ref const Prepared!(S, Owner, Factory) plan, scope ref A input, scope ref W work)
{
    alias Scalar = ScalarOf!S;
    enum realTransform = is(S == RealLayout!Scalar);
    static if (realTransform && inverse)
        alias Element = Scalar;
    else
        alias Element = Complex!Scalar;
    static if (realTransform && !inverse)
        const count = plan.spec.bins;
    else
        const count = plan.spec.length;

    auto result = allocateResult!(Element, Result)(count);
    scope Element[] output = borrow(result);
    if (output.length == count)
    {
        static if (realTransform)
        {
            static if (inverse) plan.inverse(input, output, work);
            else plan.forward(input, output, work);
        }
        else
        {
            output[] = borrow(input)[];
            static if (inverse) plan.inverse(output, work);
            else plan.forward(output, work);
        }
    }
    return result;
}

/++ Params:
        Result = Owning type, owner template or factory receiving the output
            element type. The default void selects a native GC array.
        S, Owner, Factory = Inferred real plan parameters.
        A, W = Inferred contiguous input and scratch buffer types.
        plan = Valid prepared real transform.
        input = Exactly plan.spec.length real values, preserved.
        work = Disjoint scratch of at least plan.spec.forwardScratchLength complex elements.
    Returns: A fresh owner of plan.spec.bins complex unscaled bins.
        A custom owner of the wrong length is returned without execution.
    Throws: Propagates allocation errors.
+/
auto rfft(alias Result = void, S, Owner, alias Factory, A, W)(
    ref const Prepared!(S, Owner, Factory) plan, scope auto ref A input, scope auto ref W work)
    if (is(S == RealLayout!T, T))
{
    return transformResult!(false, Result)(plan, input, work);
}

/++ Params:
        Result = Owning type, owner template or factory receiving the output
            element type. The default void selects a native GC array.
        S, Owner, Factory = Inferred real plan parameters.
        A, W = Inferred contiguous input and scratch buffer types.
        plan = Valid prepared real transform.
        input = Exactly plan.spec.bins complex values, preserved.
        work = Disjoint scratch of at least plan.spec.scratchLength complex elements.
    Returns: A fresh owner of plan.spec.length real normalized samples.
        A custom owner of the wrong length is returned without execution.
    Throws: Propagates allocation errors.
+/
auto irfft(alias Result = void, S, Owner, alias Factory, A, W)(
    ref const Prepared!(S, Owner, Factory) plan, scope auto ref A input, scope auto ref W work)
    if (is(S == RealLayout!T, T))
{
    return transformResult!(true, Result)(plan, input, work);
}

/++ Params:
        Result = Owning type, owner template or factory receiving the output
            element type. The default void selects a native GC array.
        S, Owner, Factory = Inferred complex plan parameters.
        A, W = Inferred contiguous input and scratch buffer types.
        plan = Valid prepared complex transform.
        input = Exactly plan.spec.length complex values, preserved.
        work = Disjoint scratch of at least plan.spec.scratchLength complex elements.
    Returns: A fresh owner of plan.spec.length complex unscaled bins.
        A custom owner of the wrong length is returned without execution.
    Throws: Propagates allocation errors.
+/
auto fft(alias Result = void, S, Owner, alias Factory, A, W)(
    ref const Prepared!(S, Owner, Factory) plan, scope auto ref A input, scope auto ref W work)
    if (is(S == ComplexLayout!T, T))
{
    return transformResult!(false, Result)(plan, input, work);
}

/++ Params:
        Result = Owning type, owner template or factory receiving the output
            element type. The default void selects a native GC array.
        S, Owner, Factory = Inferred complex plan parameters.
        A, W = Inferred contiguous input and scratch buffer types.
        plan = Valid prepared complex transform.
        input = Exactly plan.spec.length complex values, preserved.
        work = Disjoint scratch of at least plan.spec.scratchLength complex elements.
    Returns: A fresh owner of plan.spec.length complex normalized samples.
        A custom owner of the wrong length is returned without execution.
    Throws: Propagates allocation errors.
+/
auto ifft(alias Result = void, S, Owner, alias Factory, A, W)(
    ref const Prepared!(S, Owner, Factory) plan, scope auto ref A input, scope auto ref W work)
    if (is(S == ComplexLayout!T, T))
{
    return transformResult!(true, Result)(plan, input, work);
}
