# Radix four in mixed-length transforms · 2026-12-13

[Windows](results/four-win.csv) · [Ubuntu](results/four-linux.csv) · [PocketFFT comparison](results/four-pocket.csv)

After splitting off factors of seven, a mixed-radix plan now combines four subsequences per stage while the remaining length is divisible by four. For example, 768 uses four radix-four stages and a three-point transform. The plan reuses its existing roots and scratch. Power-of-two plans and Bluestein convolutions keep their original kernels.

Warm double complex forward medians in µs including input reset, comparing `90e3dd9` with this change.

| Samples | Windows | Ubuntu |
|---:|---:|---:|
| 28 | 0.143 → 0.076 | 0.155 → 0.094 |
| 240 | 1.275 → 1.170 | 1.367 → 1.183 |
| 768 | 6.91 → 4.19 | 5.85 → 4.01 |
| 7,168 | 90.35 → 42.13 | 90.28 → 46.25 |
| 49,152 | 630.30 → 430.40 | 703.35 → 436.00 |

Across 16 affected lengths, two precisions and two platforms, 63 of 64 forward medians improved. Ubuntu float at 1,000 increased from 12.31 to 13.35 µs with overlapping ranges of 9.49–25.07 and 9.23–27.85 µs. The five controls also varied. For example, Windows double at 343 rose from 1.65 to 1.86 µs. These single-process measurements on one host include scheduling and clock variation. Every warm batch recorded zero D GC allocation.

The Ubuntu comparison against double PocketFFT covered every complex forward bin at all 21 lengths. Maximum relative L2 differences rounded up were 2.83e−7 for float and 6.95e−16 for double.

### AddressSanitizer and plan lifetime

With LDC 1.43.0 on Ubuntu, the 65,537-point Bluestein endpoint test produced NaNs in double precision on both revisions. AddressSanitizer can move a local plan onto a fake stack to detect uses after return. In this run the D collector missed the plan's references. Allocating scratch triggered a collection and returned the address of the live chirp table. The NaN initialization of scratch also overwrote the radix-two roots.

The [endpoint test](../tests/main.d) now holds a shallow copy of the plan in thread-local storage during each LDC AddressSanitizer iteration and clears it on exit. It forces a collection before allocating scratch at 65,537 in both precisions. With stack-use-after-return detection enabled, three consecutive runs at `-O1 -g` passed. Removing only the extra root reproduced the assertion. The library, transform arithmetic and tolerances are unchanged. This test workaround does not change how the runtime scans other programs.

#### Standalone collector check

[asan_gc.d](asan_gc.d) isolates this interaction without importing dfft. A helper verifies that the collector recognizes a newly allocated slice before returning. The caller forces collection and checks the pointer again without reading the allocation. This is a diagnostic with an expected failure on the affected toolchain, separate from the passing library tests.

On Ubuntu under WSL2 with LDC 1.43.0, the results were the same at `-O0`, `-O1` and `-O3`. The failure repeated in five additional runs at `-O1`.

| Build | Stack-use-after-return detection | Result after collection |
|---|---|---|
| Plain | N/A | Live |
| ASan | Off | Live |
| ASan | On | Missing |
| ASan with a thread-local copy | On | Live |

Run from the repository root with `L` set to the LDC executable. The final command reproduces the assertion on the tested build.

```bash
mkdir -p build
"$L" -O1 -of=build/plain benchmarks/asan_gc.d
build/plain
"$L" -O1 -fsanitize=address -d-version=KeepRoot -of=build/rooted benchmarks/asan_gc.d
ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1 build/rooted
"$L" -O1 -fsanitize=address -of=build/diag benchmarks/asan_gc.d
ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=0 build/diag
ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1 build/diag
```

## Reproduction

Use the [padding comparison](padding.md#reproduce) with baseline `90e3dd9` and pass these arguments to the benchmark on both platforms.

```text
12 20 28 48 60 96 144 210 240 343 768 1000 1024 1536 3000 4093 5120 7168 12288 15625 49152
```

For the independent check, use the [external comparison commands](general.md#reproduce) with a copy of `general.d` whose main loop uses the same lengths in that order.
