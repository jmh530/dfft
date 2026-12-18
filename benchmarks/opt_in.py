"""Try a DUB configuration in a private copy of DPosterior. See opt_in.md."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = """
configuration "library" {
}
configuration "dfft" {
    dependency "dfft" version="*" optional=true
    versions "DPosteriorDfft"
}
"""

# Keep Spectrum's fields unchanged. Its three arrays hold the table, transform
# and power sum. A power-of-two complex transform needs no additional scratch.
SETUP = """        version (DPosteriorDfft)
        {
            import dfft : FftComplexPlan;
            auto spec = FftComplexPlan!double.requirements(n);
            if (!spec.initialize(roots)) assert(0);
        }
        else foreach (k, ref z; roots)"""

COMPUTE = """        version (DPosteriorDfft)
        {
            import dfft : FftComplexPlan, FftStatus;
            auto spec = FftComplexPlan!double.requirements(buffer.length);
            power[] = 0;
            for (size_t b = 0; b < x.length; b += 2 * half)
            {
                const paired = b + half < x.length;
                foreach (i; 0 .. half)
                    buffer[i] = complex(x[b + i], paired ? x[b + half + i] : 0.0);
                buffer[half .. $] = Z(0, 0);
                if (spec.tryFftInto(roots, buffer, buffer, null) != FftStatus.success) assert(0);
                foreach (i, z; buffer)
                    power[i] += z.re * z.re + z.im * z.im;
            }
            foreach (i, p; power)
                buffer[i] = complex(p, 0.0);
            if (spec.tryIfftInto(roots, buffer, buffer, null) != FftStatus.success) assert(0);
            foreach (i; 0 .. half)
                power[i] = buffer[i].re / x.length;
        }
        else
        {
"""


def prepare(source, dest):
    for part in ("source", "mir/source", "functional/source"):
        shutil.copytree(source / part, dest / part)
    for part in ("dub.sdl", "mir/dub.sdl", "functional/dub.sdl", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(source / part, dest / part)
    with (dest / "dub.sdl").open("a") as f:
        f.write(CONFIG)
    file = dest / "source/posterior/internal/spectrum.d"
    text = file.read_text()
    setup = "        foreach (k, ref z; roots)"
    start = "        // Zero padding prevents products"
    end = "    }\n\n    double lag("
    if any(text.count(marker) != 1 for marker in (setup, start, end)):
        raise ValueError("Expected DPosterior 74f7aeb spectrum implementation")
    text = text.replace(setup, SETUP)
    first = text.index(start)
    last = text.index(end, first)
    original = "".join("    " + line for line in text[first:last].splitlines(True))
    file.write_text(text[:first] + COMPUTE + original + "        }\n" + text[last:])


def run(base, compiler, mode, coverage):
    client = base / mode
    (client / "source").mkdir(parents=True)
    shutil.copyfile(ROOT / "benchmarks/consumer.d", client / "source/app.d")
    recipe = f'name "probe-{mode}"\ndependency "dposterior" path="../dposterior"\n'
    if mode != "default":
        recipe += 'dependency "dfft" path="../dfft"\n'
    if mode == "accelerated":
        recipe += 'subConfiguration "dposterior" "dfft"\nversions "ExpectDfft"\n'
    (client / "dub.sdl").write_text(recipe)
    env = dict(os.environ, DUB_HOME=str(base / "cache"), DFLAGS="-cov" if coverage else "")
    build = "debug" if coverage else "release"
    subprocess.run(["dub", "run", "--skip-registry=all", f"--compiler={compiler}",
                    f"--build={build}", "--force"], cwd=client, env=env, check=True)
    if coverage:
        report, = client.glob("*spectrum.lst")
        lines = report.read_text().splitlines()
        for operation in ("spec.tryFftInto", "spec.tryIfftInto"):
            hits, = [int(line.split("|")[0].strip() or "0") for line in lines if operation in line]
            if (hits > 0) != (mode == "accelerated"):
                raise ValueError(f"{operation} executed {hits} times in {mode}")
            print(mode, operation, hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--posterior", type=Path, default=ROOT.parent / "dposterior")
    parser.add_argument("--coverage", action="store_true", help="check DMD coverage reports")
    args = parser.parse_args()
    if not args.compiler.is_absolute():
        parser.error("pass an absolute compiler path")
    subprocess.run([args.compiler, "--version"], check=True)
    (ROOT / "build").mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="optin-", dir=ROOT / "build"))
    print(base, flush=True)
    prepare(args.posterior, base / "dposterior")
    run(base, args.compiler, "default", args.coverage)
    shutil.copytree(ROOT / "source", base / "dfft/source")
    shutil.copyfile(ROOT / "dub.json", base / "dfft/dub.json")
    run(base, args.compiler, "coexist", args.coverage)
    run(base, args.compiler, "accelerated", args.coverage)


if __name__ == "__main__":
    main()
