// Link with KissFFT compiled for double precision.
import backend_check : checkBackend;
import kiss : KissDouble;

void main()
{
    static assert(!KissDouble.inPlace && !KissDouble.supports(1));
    checkBackend!(double, KissDouble)();
}
