// From the package root, run with: dmd -run tests/run.d dmd ldc2
import std.algorithm : canFind, sort;
import std.file : dirEntries, SpanMode;
import std.process : execute, spawnProcess, wait;
import std.stdio : stderr, stdout, writeln;

private int run(string[] command)
{
    writeln(command);
    stdout.flush();
    return wait(spawnProcess(command));
}

private int runMir(string[] args)
{
    if (args.length < 3)
    {
        stderr.writeln("Pass the mir-algorithm and mir-core source directories and at least one compiler.");
        return 1;
    }
    version (Windows)
    {
        import std.file : mkdirRecurse;
        mkdirRecurse("build");
    }
    foreach (dc; args[2 .. $])
    {
        auto flags = [dc, "-i", "-Isource", "-I" ~ args[0], "-I" ~ args[1], "-preview=dip1000"];
        // Mir exports can produce an import library and an .exp file even for -run.
        version (Windows) flags ~= "-L/IMPLIB:build/mir-tests.lib";
        if (run(flags ~ ["-run", "tests/mir_buffers.d"])) return 1;
        if (run(flags ~ ["-preview=dip1008", "-run", "tests/mir_buffers.d"])) return 1;
        if (run(flags ~ ["-run", "tests/mir_results.d"])) return 1;
        auto banner = execute([dc, "--version"]);
        if (banner.status) return 1;
        auto ldc = banner.output.canFind("LDC");
        auto optimized = ldc ? ["-O2", "-enable-inlining"] : ["-O", "-inline"];
        if (run(flags ~ optimized ~ ["-run", "tests/mir_buffers.d"])) return 1;
        auto option = ldc ? "--d-version=" : "-version=";
        if (run(flags ~ [option ~ "dfft_mir_test", "-unittest", "-main", "-run", "source/dfft/mir.d"])) return 1;
        writeln(dc, " passed the Mir buffer, ownership and documentation tests.");
    }
    return 0;
}

int main(string[] args)
{
    if (args.length < 2)
    {
        stderr.writeln("Pass one or more DMD or LDC executable paths.");
        return 1;
    }
    if (args[1] == "--mir") return runMir(args[2 .. $]);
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
