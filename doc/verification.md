# Verification

The claim of this repository is that it returns the same results as
[sdpa-gmp-omp](https://github.com/Canonical111/sdpa-gmp-omp) `bd0e73b`, down to the last limb:
every final iterate (`xMat`, `yVec`, `zMat`: the size, the exponent and every limb of each
`mpf_class`) is the same, at any thread count, with or without `-march=native`. This page
explains why each change cannot alter a result, how that was checked, and how to check it on
your own machine.

## Why each change leaves the results unchanged

An `mpf` result is determined by the operation, its operands and the precision of the
destination. Every element of every matrix and vector still goes through the same sequence of
mpf operations as in sdpa-gmp-omp, on the same operands, at the same precision; the threads
share out whole elements or whole blocks, never parts of a sum.

| # | Change | Why the result cannot change |
|---|---|---|
| 1 | `SDPA_STATE_DIGEST=1` prints an FNV-1a hash of the size, exponent and limbs of every `mpf_class` of the final iterate; `bench/repro/` holds the battery, the comparator and a timing harness | Read-only; the default output is unchanged |
| 2 | The bundled GMP is configured with `-std=gnu11` (build fix for GCC 15) | Only the C dialect of GMP's configure tests and sources; the battery gives the same digests with GMP rebuilt this way |
| 3 | `mplapack/mpf_kernels.h`: inline `mpf_mul`, `mpf_add`, `mpf_sub` (with `mpf_set`, `mpf_neg`), called in the innermost loops of `Rgemm` (NN, NT, TN), `Rsyrk`, `Rtrsm`, `Rtrsm_omp` and `calF3` | Each kernel transcribes the GMP 6.2.1 routine branch for branch: the same operand truncation, the same special cases, the same result size and exponent. Where a loop copied an operand before multiplying it, the copy is dropped: at equal precision `mpf_set` keeps the top prec+1 limbs and `mpf_mul` then reads only the top prec |
| 4 | `calF3`: the product by a coefficient of +1 or -1 is built by copying limbs (`sdpa_calf3_unit.h`) | GMP stores ±1 as the limbs 0, …, 0, 1 with exponent 1; `mpf_mul` by it returns the top limbs of the other operand padded with zeros, which is what the copy builds. Any other coefficient takes the original products |
| 5 | `Rsyrk` (lower, no transpose) shares the columns of C among threads; `Rtrsm` (right, lower, transpose) shares row ranges of B | Column j of C is written only by iteration j and reads only A; row i of B is updated only from itself and A. Each element keeps its serial sequence of operations |
| 6 | The multiplication kernel copies the product with constant indices when both operands have prec limbs | Same limbs, size and exponent as `mpf_mul`; only the compiled code changes |
| 7 | 5 × 5 limb product written with `mulx` and two carry chains (`adcx`, `adox`), when the compiler targets ADX and BMI2 | It computes the same 10-limb integer as the portable loops; other precisions and other CPUs keep the portable loops |
| 8 | The subtraction kernel takes its fast path also when the minuend has prec limbs instead of prec+1 | For that shape GMP's `mpf/sub.c` subtracts as if the short operand had one more zero limb at its low end, provided the lowest limb of each operand is nonzero; the kernel builds that copy, and otherwise takes GMP's general case |
| 9 | The remaining hot `gmpxx` loops (sparse `Lal::getInnerProduct`, `Raxpy_omp`, `Rdot_serial`, the scalar products of `Rgemm`, `Rsyrk` and `Rtrsm`) call the kernels | The same mpf operation on the same operands at the same precision; the temporaries they replace had the precision and limbs of the original |
| 10 | The step-length eigenvalues: one (side, block) pair per thread | Each pair runs the operations of `Jal::getMinEigen` unchanged; the minimum over the blocks is taken afterwards in the original block order. The dual side has its own work arrays |

Commits 11 to 14 (CI, this documentation and the measured results, the licence, `CITATION.cff`)
do not change the solver; commit 11 adds the kernel tests and a comparison of the final states
with the reference to CI (see [below](#continuous-integration)).

The kernels are compiled in only when `gmp.h` is GMP 6.2.1 (the bundled release), the limbs
have 64 bits and the compiler has `unsigned __int128`. Otherwise, or with `-DMPFK_DISABLE`, the
three functions call `mpf_mul`, `mpf_add` and `mpf_sub`, so the results never depend on the
kernels. Above 16 limbs of precision (more than 960 bits) the GMP functions are called too.

## Kernel tests

| Test | What it compares | Cases | Different |
|---|---|---:|---:|
| [`tests/mpf_kernels_check.cpp`](../tests/mpf_kernels_check.cpp) | The kernels with `mpf_mul`, `mpf_add`, `mpf_sub` at seventeen precisions from 64 to 1000 bits (2 to 16 limbs, every size the kernels handle, and 17 limbs, where GMP's functions are called): near-equal exponents, runs of zero and all-ones limbs, cancellation, zeros, both signs, every aliasing pattern, operands wider than the result | 51 million | 0 |
| [`tests/mpf_sub_short_check.cpp`](../tests/mpf_sub_short_check.cpp) | The subtraction and addition kernels with GMP near the shape of the fast path (a minuend of prec limbs), at 2 to 10 limbs | 54 million, 19.7 million of that exact shape | 0 |
| [`tests/calf3_unit_check.cpp`](../tests/calf3_unit_check.cpp) | The ±1 shortcut of `calF3` with the original `gmpxx` sequence at seven precisions, coefficients stored in 1, 2 or prec+1 limbs, near-cancelling accumulators | 2 million cases, both steps (4 million comparisons) | 0 |

The kernel tests were run with `-march=native` on a CPU with ADX (the `mulx` product) and
without it (the portable loops). They detect the faults they are meant to: 26 of 28 deliberate
faults planted in the kernels are reported (the other two are equivalent rewrites), and the two
plausible simplifications of the ±1 shortcut (adding the sum directly, dropping the zero limbs)
are reported in 14% and 2% of the `calF3` cases. The 5 × 5 product was also compared with
`mpn_mul_n` on 4 million operand pairs, including all-ones limbs: no difference.

## The reproducibility battery

[`bench/repro/repro_check.sh`](../bench/repro/repro_check.sh) runs 9 problems: 8 from SDPLIB
(`control1`, `theta1`, `truss5`, `hinf1`, `qap5`, `control2`, `mcp124-1`, `gpp100`) and the
bundled `example1`, with the bundled `param.sdpa` (256 bits). Each runs at 1, 2 and 4 threads,
with the four-thread run repeated (`example1` at 1 and 4 threads only), and prints the
final-state digest.
[`compare_digests.py`](../bench/repro/compare_digests.py) then checks that each problem gave one
digest across threads and repeats, and that every digest equals the reference.

| Build | Problems | One digest per problem, across threads and repeats | Same digests as sdpa-gmp-omp `bd0e73b` |
|---|---|:---:|:---:|
| sdpa-gmp-omp `bd0e73b` + read-only digest (commit 1; reference) | all 9 | 9/9 | — |
| commit 2 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 3 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 4 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 5 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 6 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 7 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 8 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 9 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| commit 10 | first 5 (`QUICK=1`) | 5/5 | **5/5** |
| final code, default build (`-march=native`) | all 9 | 9/9 | **9/9** |
| final code, portable build (`--disable-march-native`) | all 9 | 9/9 | **9/9** |

`hinf1` and `gpp100` end with `pFEAS` and `qap5` with `pdFEAS`, in sdpa-gmp-omp as well; the
digest covers the last iterate, which is the same in every build.

The final-state digests of the reference:

| Problem | Iterations | Phase | Final-state digest |
|---|---:|---|---|
| control1 | 46 | pdOPT | `b93f779dbf901fb7` |
| theta1 | 43 | pdOPT | `56c9ac1a5291e4ba` |
| truss5 | 48 | pdOPT | `22406529d2229078` |
| hinf1 | 58 | pFEAS | `fa7a923f4ee42980` |
| qap5 | 43 | pdFEAS | `cdfc4b649d6f377f` |
| control2 | 49 | pdOPT | `8ea8ba432c6ad9fe` |
| mcp124-1 | 42 | pdOPT | `c372dc1994c7369e` |
| gpp100 | 61 | pFEAS | `69ba3b1527c11a65` |
| example1 | 39 | pdOPT | `84f1dead5cc96748` |

## Continuous integration

Two steps of the OpenMP build job build the kernel tests against the bundled GMP, with and
without `-march=native`, and require 0 differences; they also run the `calF3` test. Then
`control1`, `theta1` and `truss5` must end, at one and two threads, in the final state recorded
in [`bench/repro/results/ref.tsv`](../bench/repro/results/ref.tsv). The portable-build job
checks the same final states on its build without `-march=native`. The other jobs of
sdpa-gmp-omp run unchanged.

## Platform support and limits

- **Tested:** x86-64 Linux, GCC 9.4 (Ubuntu 20.04 under WSL2, Intel Core i7-1065G7) and the
  GCC 15 of GitHub's `ubuntu-latest` runners (Ubuntu 26.04).
- **Not run:** macOS and aarch64; the results were not checked with compilers other than GCC. On a
  GMP other than 6.2.1 (for example Homebrew's, which sdpa-gmp-omp uses on macOS) the kernels are
  compiled out and the solver behaves as sdpa-gmp-omp.
- **Precision:** all the measurements use the bundled `param.sdpa` (256 bits, 5 limbs). The
  kernels cover precisions of 2 to 16 limbs (up to 960 bits) and the kernel test covers all of
  them; the `mulx` product is used at 5 limbs only.
- **The sparse Schur complement** path of sdpa-gmp-omp is not exercised by the SDPLIB battery,
  whose problems all take the dense path.

## Checking a build on your own machine

```bash
bench/repro/repro_check.sh ./sdpa_gmp mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

`QUICK=1` runs only the first five problems (a few minutes). `EXTRA="file.dat-s:param.sdpa"`
adds your own problems; for those, compare against the digests that sdpa-gmp-omp gives on the
same machine.
