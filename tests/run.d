// From the package root, run with: dmd -run tests/run.d dmd ldc2
import std.algorithm : sort;
import std.file : dirEntries, SpanMode;
import std.process : spawnProcess, wait;
import std.stdio : stderr, stdout, writeln;

private int run(string[] command)
{
    writeln(command);
    stdout.flush();
    return wait(spawnProcess(command));
}

int main(string[] args)
{
    if (args.length < 2)
    {
        stderr.writeln("Pass one or more DMD or LDC executable paths.");
        return 1;
    }
    string[] examples;
    foreach (entry; dirEntries("examples", "*.d", SpanMode.shallow))
        if (entry.isFile) examples ~= entry.name;
    if (!examples.length)
    {
        stderr.writeln("No D examples found.");
        return 1;
    }
    sort(examples);

    foreach (dc; args[1 .. $])
    {
        auto flags = [dc, "-i", "-Isource"];
        if (run(flags ~ ["-unittest", "-run", "tests/main.d"])) return 1;
        flags ~= "-preview=dip1000";
        if (run(flags ~ ["-unittest", "-run", "tests/main.d"])) return 1;
        if (run(flags ~ ["-run", "tests/allocation.d"])) return 1;
        if (run(flags ~ ["-O", "-release", "-run", "tests/checked.d"])) return 1;
        auto stackFlags = flags ~ ["-O", "-release"];
        version (Windows) stackFlags ~= "-L/STACK:1048576";
        if (run(stackFlags ~ ["-run", "tests/fixed_stack.d"])) return 1;
        if (run(flags ~ ["-O", "-run", "tests/sweep.d"])) return 1;
        foreach (file; examples)
            if (run(flags ~ ["-run", file])) return 1;
        writeln(dc, " passed both unit suites, the DFT sweep and ", examples.length, " examples.");
    }
    return 0;
}
