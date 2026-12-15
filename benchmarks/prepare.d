// Experimental consumer module, deliberately independent of Mir and allocators.
module prepare;

import dfft : ComplexLayout, RealLayout;
import std.complex : Complex;
import std.traits : Unqual;

// A table owner must provide the same backing storage for mutable setup
// and const execution. Construct it here so no existing slice is captured.
private struct Prepared(S, Owner)
{
    static if (is(S == RealLayout!T, T) || is(S == ComplexLayout!T, T))
    {
        private alias Scalar = T;
        private alias Z = Complex!T;
    }
    else static assert(false, "Expected a native FFT layout");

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
    Owner = Table owner constructed from a complex element count. The
        default void selects a fresh GC array. Owner must keep storage
        alive across moves and supported copies, and provide mutable
        and const slices via owner[]. Never use a borrowing adapter.
    S = Inferred native RealLayout or ComplexLayout for float or double.
    spec = Transform requirements, including the requested length.
Returns: A prepared value containing the specification and initialized
    storage. Check result.spec.length before use. It is zero for an
    invalid spec or a short allocation. Zero table elements can be valid.
Throws: Propagates owner construction errors.
+/
auto prepareFft(Owner = void, S)(S spec)
{
    return Prepared!(Unqual!S, Owner)(spec);
}
