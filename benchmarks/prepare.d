// Experimental consumer module, deliberately independent of Mir and allocators.
module prepare;

import dfft : ComplexLayout, RealLayout;
import std.complex : Complex;
import std.traits : Unqual;

private template ScalarOf(S)
{
    static if (is(S == RealLayout!T, T) || is(S == ComplexLayout!T, T))
        alias ScalarOf = T;
    else static assert(false, "Expected a native FFT layout");
}

// A table owner must provide the same backing storage for mutable setup
// and const execution. Construct it here so no existing slice is captured.
private struct Prepared(S, Owner)
{
    private alias Scalar = ScalarOf!S;
    private alias Z = Complex!Scalar;

    private S description;
    static if (is(Owner == void)) private Z[] tables;
    else private Owner tables;

    @disable this();

    private this(S spec)
    {
        if (!spec.length) return;
        static if (is(Owner == void))
            tables = new Z[spec.tableLength];
        else
            tables = Owner(spec.tableLength);
        scope Z[] data = tables[];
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
            description.forward(tables[], input, bins, work);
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
            description.inverse(tables[], bins, output, work);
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
            description.forward(tables[], buffer, work);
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
            description.inverse(tables[], buffer, work);
        }
    }
}

/++
Params:
    Owner = Storage template, concrete owner type or void (default GC array).
        For both real and complex transforms of precision T, a template
        receives Complex!T. The resulting owner must accept a complex
        element count, keep its storage alive across moves and supported
        copies, and expose mutable and const slices via owner[].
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
    static if (__traits(isTemplate, Owner))
        alias Storage = Owner!(Complex!(ScalarOf!Layout));
    else
        alias Storage = Owner;
    return Prepared!(Layout, Storage)(spec);
}
