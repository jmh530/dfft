"""Replay the retained CmdStanD study with dfft in the paired slot (Ubuntu)."""
from pathlib import Path
import os
import subprocess as sp
import sys
import tempfile

study = Path(sys.argv[1]).resolve()
ldc = sys.argv[2]
refs = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else study.parent / "tail-ess/.dub/refs"
assert Path(ldc).is_absolute()
sp.run([ldc, "--version"], check=True, stdout=sp.DEVNULL)
root = Path(__file__).resolve().parents[1]
lib = study / "local/usr/lib/x86_64-linux-gnu"
env = dict(os.environ, LD_LIBRARY_PATH=str(lib))
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    # Retain all ranking, truncation, direct summation and timing code.
    src = (study / "pairedfft.d").read_text()
    src = src.replace("Complex!double[] roots, buffer;", """
    import dfft : FftPlan;
    FftPlan[] plans;
    Complex!double[] buffer;""")
    src = src.replace("const prev = roots.length;", "const prev = buffer.length;")
    a = src.index("if (roots.length")
    b = src.index("buffer.length = power", a)
    src = src[:a] + """if (prev != padded) plans = [FftPlan(padded)];
        """ + src[b:]
    src = src.replace("prev!=roots.length", "prev!=padded")
    src = src.replace("transform!false();", "plans[0].forwardUnordered(buffer);")
    src = src.replace("transform!true();", "plans[0].inverseUnordered(buffer);")
    src = src.replace("covariances[lag].re / covariances.length", "covariances[lag].re")
    a = src.index("    // Radix-2 decimation")
    b = src.index("\n}\n", a)
    (out / "pairedfft.d").write_text(src[:a] + src[b:])
    flags = [ldc, "-O3", "-release", "-boundscheck=on", "-enable-inlining",
             "-mcpu=native", "-I" + str(root / "source"), root / "source/dfft.d",
             out / "pairedfft.d"]
    sp.run(flags + [study / "validate.d", "-of=check"], cwd=out, check=True)
    for name in ("valid", "simple"):
        with (study.parent / "tail-review" / (name + ".txt")).open() as data:
            rows = sp.check_output([out / "check"], stdin=data, text=True).splitlines()
            data.seek(0)
            print(name, "total", sum(1 for _ in data), "finite", len(rows),
                  "max relative", max(float(r.split()[-1]) for r in rows), file=sys.stderr)
            if name == "simple":
                print(rows[9], file=sys.stderr)
    driver = (study / "compare.d").read_text().replace('"paired"', '"dfft"')
    # The original tail-ess worktree can be removed after the study.
    # Point the temporary driver at a retained fixture directory instead.
    (out / "refs").symlink_to(refs, target_is_directory=True)
    driver = driver.replace("../tail-ess/.dub/refs/", "refs/")
    driver = driver.replace("median_ms,kernel_ms", "median_ms,min_ms,max_ms,kernel_ms")
    driver = driver.replace("%.6f,%d,%.5g", "%.6f,%.6f,%.6f,%d,%.5g")
    driver = driver.replace("kernels[i][6]/", "times[i][0]/1e6,times[i][12]/1e6,kernels[i][6]/")
    (out / "run.d").write_text(driver)
    sp.run(flags + [out / "run.d", study / "purefft.d", study / "externalfft.d",
                    study / "dfftw3/fftw3.d", "-I" + str(study),
                    "-L-L" + str(lib), "-L-l:libfftw3.so.3", "-of=replay"],
           cwd=out, check=True)
    sp.run([out / "replay"], cwd=out, env=env, check=True)
