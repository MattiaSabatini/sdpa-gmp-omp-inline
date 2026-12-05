# Performance

All timings: Intel Core i7-1065G7 (4 cores / 8 threads, AVX-512, ADX), Ubuntu 20.04 under WSL2,
GCC 9.4, the bundled GMP 6.2.1, the bundled `param.sdpa` (256 bits, 5 limbs). Every solver was
built from source with `./configure --enable-openmp=yes` and `make`; the portable build adds
`--disable-march-native`. One-thread runs are pinned to one core, four-thread runs to four
distinct physical cores (`taskset`). Runs are interleaved: each round runs every build once, in
rotating order, so slow phases of the machine fall on all builds alike. Every timed run of this
repository ended in the reference final state, and every run of sdpa-gmp-omp, which prints no
digest, took the same number of iterations to the same phase.

## Full solves

Wall time, minimum / median of 5 rounds; the speed-up is on the minimum, relative to
sdpa-gmp-omp `bd0e73b`. The laptop was in use during the runs (other applications, file
synchronisation), which shows in the spread between minimum and median; other load can only
raise a time, so the minimum is the stable figure.

| Problem | Threads | sdpa-gmp-omp `bd0e73b` | default build | portable build |
|---|---:|---:|---:|---:|
| theta1 | 1 | 3.95 s / 5.07 s | 3.19 s / 3.53 s (**1.24×**) | 3.32 s / 4.44 s (**1.19×**) |
| theta1 | 4 | 3.63 s / 4.10 s | 2.59 s / 3.56 s (**1.40×**) | 2.85 s / 3.05 s (**1.27×**) |
| control2 | 1 | 4.95 s / 6.13 s | 3.04 s / 4.29 s (**1.63×**) | 4.18 s / 5.87 s (**1.18×**) |
| control2 | 4 | 3.18 s / 6.04 s | 1.67 s / 1.96 s (**1.90×**) | 2.09 s / 2.77 s (**1.52×**) |
| qap5 | 1 | 3.63 s / 4.88 s | 2.69 s / 2.85 s (**1.35×**) | 2.90 s / 4.14 s (**1.25×**) |
| qap5 | 4 | 3.63 s / 4.09 s | 1.96 s / 2.80 s (**1.85×**) | 2.33 s / 3.46 s (**1.56×**) |
| truss5 | 1 | 16.86 s / 20.68 s | 9.97 s / 15.14 s (**1.69×**) | 13.84 s / 16.15 s (**1.22×**) |
| truss5 | 4 | 12.46 s / 19.27 s | 5.89 s / 7.45 s (**2.12×**) | 7.17 s / 8.55 s (**1.74×**) |
| mcp124-1 | 1 | 21.80 s / 30.85 s | 18.13 s / 23.22 s (**1.20×**) | 18.60 s / 26.36 s (**1.17×**) |
| mcp124-1 | 4 | 14.47 s / 18.41 s | 9.59 s / 11.39 s (**1.51×**) | 11.94 s / 14.49 s (**1.21×**) |
| gpp100 | 1 | 53.83 s / 60.23 s | 34.49 s / 40.00 s (**1.56×**) | 44.19 s / 60.47 s (**1.22×**) |
| gpp100 | 4 | 28.36 s / 42.83 s | 21.38 s / 22.83 s (**1.33×**) | 22.24 s / 35.39 s (**1.28×**) |

On one thread the wall time and the CPU time (user time) agree, so the minima there are not an
artefact of the load. Speed-up of the minimum user time on one thread:

| Problem | default build | portable build |
|---|---:|---:|
| theta1 | 1.24× | 1.20× |
| control2 | 1.63× | 1.20× |
| qap5 | 1.36× | 1.25× |
| truss5 | 1.70× | 1.22× |
| mcp124-1 | 1.20× | 1.18× |
| gpp100 | 1.56× | 1.22× |

The portable build lacks the `mulx`/`adcx`/`adox` product and the rest of the code generated for
this CPU, and it is compared with sdpa-gmp-omp built with `-march=native`, sdpa-gmp-omp's default;
it is still 1.17–1.25× faster on one thread. On one thread the default build gains most on
`truss5`, `control2` and `gpp100`. On four cores it gains more than on one thread on five of the
six problems (all but `gpp100`): commit 5 threads the two parts of the dense Cholesky that ran on
one thread, and commit 10 the step-length eigenvalues.

## Effect of each commit

Wall time of full solves, minimum of 5 rounds, each commit built on its own as the
default build; the speed-up is relative to commit 1, which computes exactly what sdpa-gmp-omp
`bd0e73b` computes:

| Commit | theta1, 1 thr. | theta1, 4 thr. | control2, 1 thr. | control2, 4 thr. | qap5, 1 thr. | qap5, 4 thr. | truss5, 1 thr. | truss5, 4 thr. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 digest (= sdpa-gmp-omp `bd0e73b`) | 3.40 s (1.00×) | 2.72 s (1.00×) | 3.63 s (1.00×) | 2.43 s (1.00×) | 3.14 s (1.00×) | 3.10 s (1.00×) | 13.31 s (1.00×) | 11.51 s (1.00×) |
| 2 GMP built as C11 | 3.33 s (1.02×) | 2.76 s (0.99×) | 3.79 s (0.96×) | 2.36 s (1.03×) | 3.27 s (0.96×) | 3.08 s (1.01×) | 15.16 s (0.88×) | 11.44 s (1.01×) |
| 3 inline mpf kernels | 3.32 s (1.02×) | 2.49 s (1.09×) | 3.32 s (1.09×) | 2.68 s (0.91×) | 3.02 s (1.04×) | 2.57 s (1.21×) | 14.70 s (0.91×) | 10.27 s (1.12×) |
| 4 ±1 shortcut in `calF3` | 2.96 s (1.15×) | 2.88 s (0.94×) | 3.30 s (1.10×) | 2.35 s (1.03×) | 3.28 s (0.96×) | 2.70 s (1.15×) | 12.65 s (1.05×) | 9.31 s (1.24×) |
| 5 threaded `Rsyrk`/`Rtrsm` | 3.11 s (1.09×) | 2.46 s (1.11×) | 3.52 s (1.03×) | 2.13 s (1.14×) | 2.74 s (1.15×) | 2.41 s (1.29×) | 13.15 s (1.01×) | 8.80 s (1.31×) |
| 6 fixed-size product | 2.95 s (1.15×) | 2.27 s (1.20×) | 3.44 s (1.06×) | 2.29 s (1.06×) | 2.70 s (1.16×) | 2.17 s (1.43×) | 13.14 s (1.01×) | 8.77 s (1.31×) |
| 7 `mulx`/`adcx`/`adox` product | 2.50 s (1.36×) | 1.95 s (1.39×) | 3.03 s (1.20×) | 2.31 s (1.05×) | 2.41 s (1.30×) | 1.85 s (1.68×) | 9.46 s (1.41×) | 7.51 s (1.53×) |
| 8 subtraction fast path | 2.47 s (1.38×) | 1.91 s (1.42×) | 3.08 s (1.18×) | 2.23 s (1.09×) | 2.51 s (1.25×) | 1.85 s (1.68×) | 10.74 s (1.24×) | 7.51 s (1.53×) |
| 9 remaining `gmpxx` loops | 2.41 s (1.41×) | 1.86 s (1.46×) | 2.44 s (1.49×) | 2.17 s (1.12×) | 2.37 s (1.32×) | 1.74 s (1.78×) | 10.22 s (1.30×) | 7.92 s (1.45×) |
| 10 threaded step-length eigenvalues | 2.49 s (1.37×) | 1.68 s (1.62×) | 2.51 s (1.45×) | 1.75 s (1.39×) | 2.13 s (1.47×) | 1.67 s (1.86×) | 11.17 s (1.19×) | 6.60 s (1.74×) |

Commits 1 and 2 run the same solver code (commit 2 changes only the C dialect of the bundled GMP's
build), so the difference between their rows, up to 14% on `truss5` on one thread, shows the noise
of these runs. Beyond it, the largest steps are commits 3 to 7 together (1.2–1.4× on one thread on
every problem), led by the 5 × 5 `mulx` product of commit 7, and the remaining `gmpxx` loops on
`control2` (commit 9). Commits 5 and 10 thread work that ran on one thread, so they are meant for
four-core runs; on one thread their rows move by about as much as the noise. The commit messages
give a focused measurement of each change on its own, with more runs.

## Reproducing the measurements

[`bench/repro/speed_bench.sh`](../bench/repro/speed_bench.sh) runs the same kind of interleaved
comparison between any binaries and prints minima and medians (here 5 rounds, 4 threads):

```bash
bench/repro/speed_bench.sh 5 4 times.tsv old=/path/to/sdpa-gmp-omp/sdpa_gmp new=./sdpa_gmp
```

On a laptop the clock depends on temperature and on what else runs; compare builds only within
one interleaved run, and set `OMP_NUM_THREADS` to the number of physical cores. The raw rows of
the tables above are in [`bench/repro/results/`](../bench/repro/results/).
