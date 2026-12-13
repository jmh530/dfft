# Radix seven · 2026-12-13

[Windows](results/seven-win.csv) · [Ubuntu](results/seven-linux.csv) · [PocketFFT comparison](results/seven-pocket.csv)

The new mixed-radix path handles factors of seven directly. At 210 samples it splits the input into seven strided transforms of length 30. At 77 samples the factor 11 still requires Bluestein.

Warm double complex forward medians in µs including input reset, comparing `19313f0` with this change. Scratch counts are complex elements.

| Samples | Scratch | Windows | Ubuntu |
|---:|---:|---:|---:|
| 49 | 96 → 49 | 0.585 → 0.182 | 0.577 → 0.185 |
| 210 | 512 → 210 | 4.25 → 1.18 | 4.23 → 1.13 |
| 1,000 | 1,000 → 1,000 | 6.26 → 6.08 | 5.81 → 6.00 |
| 2,401 | 6,144 → 2,401 | 76.12 → 15.92 | 73.55 → 15.78 |
| 7,168 | 16,384 → 7,168 | 254.35 → 90.83 | 251.80 → 77.78 |
| 16,807 | 49,152 → 16,807 | 830.80 → 134.10 | 833.60 → 134.65 |

All 11 lengths that switched algorithms had lower medians in both precisions on both platforms. Warm batches allocated zero D GC bytes. The five controls (77, 240, 1,000, 3,000 and 65,536) varied in both directions. For example, Ubuntu double at 1,000 took about 3% longer. These single-process measurements from one host include scheduling and clock variation.

The [unit tests](../tests/main.d) compare against direct sums, exercise packed real transforms and check workspace sizes. On Ubuntu the maximum relative L2 difference across all 16 complex forward transforms against double PocketFFT was 2.12e−7 for float and 4.43e−16 for double, rounded up.

## Reproduction

Use the [padding study commands and measurement procedure](padding.md#reproduce) with baseline `19313f0` and pass these arguments to the benchmark executable on both platforms. With no arguments the driver retains the original padding study lengths.

```text
7 14 21 35 49 77 98 210 240 343 1000 2401 3000 7168 16807 65536
```

For the independent check, use the [external comparison commands](general.md#reproduce) with a copy of `general.d` whose main loop uses the same lengths in that order. The comparison covers every complex forward bin. The real rows use GeneralPlan and exclude packing.
