# sdpa-gmp-omp-inline

A faster build of the arbitrary-precision SDP solver **sdpa-gmp**. It returns the same results as
[sdpa-gmp-omp](https://github.com/Canonical111/sdpa-gmp-omp), the reproducible OpenMP fork it is
built on: every final iterate is identical, limb for limb, at any thread count. sdpa-gmp-omp, in
turn, adds OpenMP threading to the original
[nakatamaho/sdpa-gmp](https://github.com/nakatamaho/sdpa-gmp), with results independent of the
thread count.

On full solves of SDPLIB problems it is **1.2–1.7×** faster than sdpa-gmp-omp on one thread
and **1.3–2.1×** on four cores, with the default build. Most of the gain comes from the
arithmetic, so it is there on one thread as well; on four cores the newly threaded parts add
to it on five of the six problems.

The time of sdpa-gmp goes mostly into GMP's `mpf_mul`, `mpf_add` and `mpf_sub` on numbers of a
few limbs (five at the default 256 bits), where the cost of the call, the temporaries and the
general-purpose limb loops is larger than the arithmetic itself. This repository transcribes
those three functions from GMP 6.2.1, branch for branch, as inline kernels with fixed-size limb
loops, and calls them in the hot loops; each returns the same limbs as GMP. It also threads three
parts that still ran on one thread, without splitting any sum: `Rsyrk` and `Rtrsm` in the dense
Schur-complement Cholesky, and the step-length eigenvalues.

The sibling repositories [sdpa-dd-omp-simd](https://github.com/MattiaSabatini/sdpa-dd-omp-simd) and
[sdpa-qd-omp-simd](https://github.com/MattiaSabatini/sdpa-qd-omp-simd) do the same for the
double-double and quad-double solvers with SIMD kernels. Those numbers have a fixed size, so
several fit in one vector register; an `mpf` number is a run of limbs linked by carries, so here
the gain comes from inlining the arithmetic instead, hence the name.

## Lineage

| | Repository | What it adds |
|---|---|---|
| 1 | [nakatamaho/sdpa-gmp](https://github.com/nakatamaho/sdpa-gmp) `ca110db` | SDPA in arbitrary-precision arithmetic (GMP `mpf`; the bundled `param.sdpa` asks for 200 bits, which GMP rounds up to 256) |
| 2 | [Canonical111/sdpa-gmp-omp](https://github.com/Canonical111/sdpa-gmp-omp) `bd0e73b` | Threads the dominant regions with results independent of the thread count; a re-derived dense/sparse choice for the Schur complement; exit-status and robustness fixes. Its documentation is kept unchanged in [README.sdpa-gmp-omp.md](README.sdpa-gmp-omp.md), [INSTALL.md](INSTALL.md), [BENCHMARKS.md](BENCHMARKS.md) and [doc/technical.pdf](doc/technical.pdf). |
| 3 | **this repository** | The exact mpf kernels and the other changes below |

## Installation

### Requirements

| Component | Debian/Ubuntu package | Tested versions | Notes |
|---|---|---|---|
| GCC (C and C++, with OpenMP) and GNU make | `build-essential` | GCC 9.4 (Ubuntu 20.04) and GCC 15 (Ubuntu 26.04, GitHub's `ubuntu-latest`); make 4.2.1 | Clang builds it too; the results were checked with GCC only |
| Autotools: autoconf, automake, libtool | `autoconf automake libtool` | autoconf 2.69, automake 1.16.1, libtool 2.4.6 (Ubuntu 20.04) | This repository ships no `configure`; `autoreconf -fi` generates it |
| GMP 6.2.1 | bundled | — | Built automatically by `make`; the kernels are compiled in only against this release |
| SPOOLES 2.2 | bundled | — | Built automatically |
| xz, Python 3 (optional) | `xz-utils`, `python3` | xz 5.2.4, Python 3.8 | Only for the [reproducibility check](#reproducibility) |

### Quick install (Debian/Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y build-essential autoconf automake libtool
git clone https://github.com/MattiaSabatini/sdpa-gmp-omp-inline.git
cd sdpa-gmp-omp-inline
bash .claude/skills/install-sdpa-omp/scripts/install.sh
```

The script checks that every tool is there, runs `autoreconf`, configures with OpenMP, builds
(the bundled GMP included), solves `example1` and checks that the OpenMP runtime is linked. It
ends with `DONE`, or with `FATAL` and the log of the step that failed. It makes the build
described below; the binary is `./sdpa_gmp`. Options: `--prefix DIR` also copies it to
`DIR/bin`; `--serial` builds without OpenMP.

### The same build by hand

```bash
autoreconf -fi
./configure --enable-openmp=yes
make -j"$(nproc)"
```

- `autoreconf -fi` generates `configure`. Run it again after every `git pull`.
- `--enable-openmp=yes` builds the threaded solver.
- `make -j"$(nproc)"` compiles on all cores, the bundled GMP and SPOOLES included. It has
  nothing to do with the number of threads the solver uses (see [Usage](#usage)).

As in sdpa-gmp-omp, the solver is compiled with `-march=native` by default, so the binary runs
only on CPUs with the instruction set of the build machine. On x86-64 CPUs with ADX and BMI2
(Intel Broadwell 2014+, AMD Zen 2017+) this also selects the `mulx`/`adcx`/`adox` product at
256 bits. For a binary that runs on any x86-64 CPU:

```bash
./configure --enable-openmp=yes --disable-march-native
```

It gives the same results, more slowly (see [doc/performance.md](doc/performance.md)).

### Check the installation

```bash
./sdpa_gmp -ds example1.dat-s -o example1.out -p param.sdpa
grep -E 'phase.value|objValPrimal' example1.out     # pdOPT and -4.1900000000000000e+01
nm sdpa_gmp | grep -i -m1 gomp                      # a GOMP symbol: OpenMP is linked
```

To compare the kernels with the GMP they were built against, on your CPU (a few seconds):

```bash
g++ -O2 -march=native -Implapack -Iexternal/i/GMP/include tests/mpf_kernels_check.cpp \
    external/i/GMP/lib/libgmp.a -o mpf_kernels_check
./mpf_kernels_check | tail -1                       # ... 0 different
```

To check that the results are identical, see [Reproducibility](#reproducibility).

### macOS and other notes

- **macOS:** sdpa-gmp-omp builds there against Homebrew's GMP (`--with-system-gmp`), because
  the bundled GMP 6.2.1 predates arm64; see [INSTALL.md](INSTALL.md). With any GMP other than
  6.2.1 the kernels are compiled out and GMP's own functions run: the results are the same as
  sdpa-gmp-omp's with that GMP, without most of the speed-up. The changes of this repository
  have not been run on macOS.
- [INSTALL.md](INSTALL.md) is sdpa-gmp-omp's installation guide, kept unchanged, with
  troubleshooting and the choice of thread count. Its commands apply as written to a clone of
  this repository.

## Usage

```bash
OMP_NUM_THREADS=4 ./sdpa_gmp -ds problem.dat-s -o problem.out -p param.sdpa
```

Input, output and parameter files are as for sdpa-gmp-omp; the precision is the `precision`
line of the parameter file. Set `OMP_NUM_THREADS` to the number of physical cores. The
environment variables of sdpa-gmp-omp are described in [doc/technical.pdf](doc/technical.pdf);
this repository adds one:

| Variable | Effect |
|---|---|
| `SDPA_STATE_DIGEST=1` | Print a 64-bit hash of every limb of the final iterate, to compare runs and builds |

## Changes

On top of sdpa-gmp-omp `bd0e73b`; the source explains, next to each change, why it cannot alter a
result:

- `SDPA_STATE_DIGEST` and a reproducibility battery in [`bench/repro/`](bench/repro/).
- Build fix: the bundled GMP is configured as GNU C11 (`-std=gnu11`), which GCC 15 needs.
- Inline exact copies of `mpf_mul`, `mpf_add` and `mpf_sub` in the innermost loops of `Rgemm`,
  `Rsyrk`, `Rtrsm` and `calF3`.
- Exact shortcut in `calF3` for ±1 constraint coefficients.
- `Rsyrk` and `Rtrsm` threaded in the dense Schur-complement Cholesky.
- Fixed-size product when both operands fill the precision.
- 5 × 5 limb product with `mulx`, `adcx` and `adox` (x86-64 with ADX and BMI2).
- Fast path in the subtraction when the minuend has prec limbs instead of prec+1.
- The remaining hot `gmpxx` loops (sparse inner product, `Raxpy`, `Rdot`, scalar products in
  `Rgemm`, `Rsyrk`, `Rtrsm`) routed through the kernels.
- The step-length eigenvalues computed one block per thread.
- The NT matrix product used in the Cholesky update processes two output columns
  together to reuse entries of the left operand. Each column keeps its original
  GMP reduction order. Small products and panels too narrow for the outer OpenMP
  team retain the single-column loop.
- Lower-triangular solves with unit stride (`Rtrsv`) reuse one product temporary
  for forward or backward substitution. The inline multiply and subtract retain
  the original order; forward substitution keeps the gmpxx expression if the
  destination precision differs from the temporary's.

Every element keeps the sequence of mpf operations of sdpa-gmp-omp, at the same precision, and
no sum is split between threads.

## Results

Full solves with the bundled `param.sdpa` (256 bits), minimum of 5 interleaved rounds, Intel Core
i7-1065G7 (4 cores), default build (`-march=native`):

| Problem | sdpa-gmp-omp, 1 thread | **this**, 1 thread | sdpa-gmp-omp, 4 threads | **this**, 4 threads |
|---|---:|---:|---:|---:|
| theta1 (m = 104) | 3.95 s | **3.19 s (1.24×)** | 3.63 s | **2.59 s (1.40×)** |
| control2 (m = 66) | 4.95 s | **3.04 s (1.63×)** | 3.18 s | **1.67 s (1.90×)** |
| qap5 (m = 136) | 3.63 s | **2.69 s (1.35×)** | 3.63 s | **1.96 s (1.85×)** |
| truss5 (m = 208) | 16.86 s | **9.97 s (1.69×)** | 12.46 s | **5.89 s (2.12×)** |
| mcp124-1 (m = 124) | 21.80 s | **18.13 s (1.20×)** | 14.47 s | **9.59 s (1.51×)** |
| gpp100 (m = 101) | 53.83 s | **34.49 s (1.56×)** | 28.36 s | **21.38 s (1.33×)** |

Speed-ups are relative to sdpa-gmp-omp `bd0e73b`, built the same way. The laptop was in use
during the runs, so the minimum, which other load can only raise, is the stable figure. The
portable build (`--disable-march-native`), the medians, the effect of each commit and the method:
[doc/performance.md](doc/performance.md). sdpa-gmp-omp's own comparison with nakatamaho/sdpa-gmp,
on machines with up to 128 cores, is in [README.sdpa-gmp-omp.md](README.sdpa-gmp-omp.md).

**Full NPA solve vs. the previous inline build (`563affe5`).** On an Intel
Core i9-13900K, the 763-variable NPA instance took the following solver-process
wall times (GCC 9.4, bundled GMP 6.2.1, 200 bits requested, one thread per
physical performance core). Medians are from three alternating pairs after a
warm-up pair; model generation is excluded.

| Threads | Previous | Updated | Time saved |
|---:|---:|---:|---:|
| 1 | 104.559 s | 103.247 s | 1.25% |
| 4 | 29.846 s | 28.819 s | 3.44% |
| 8 | 17.159 s | 16.202 s | 5.57% |

Both solvers reached `pdOPT` in 47 iterations with the same objectives,
feasibility errors and final-state digest. At four threads, a separate check
also compared the GMP representations of `xMat`, `yVec` and `zMat` byte for
byte **after every iteration**: all 47 iterates matched.
[NPA and SDPLIB control timings](bench/repro/results/rtrsv-full-solves.tsv).

**Two-column update vs. the previous release (`a371dbc`).** Full solver-process
times on the same i9-13900K (GMP 6.2.1, 200 bits requested), excluding model
generation. The table shows medians at four and eight pinned performance cores.

| NPA instance | Threads | Previous | Two-column | Time saved |
|---|---:|---:|---:|---:|
| 763 variables, 47 iterations | 4 | 28.844 s | 28.432 s | 1.43% |
| 763 variables, 47 iterations | 8 | 16.206 s | 15.995 s | 1.30% |
| 318 variables, 22 iterations | 4 | 1.796 s | 1.778 s | 1.02% |
| 318 variables, 22 iterations | 8 | 1.157 s | 1.149 s | 0.76% |

The paired update won all three measured comparisons per row on the larger
instance and all six on the smaller one. On the latter, it saved 0.21% at
one thread (six comparisons). On `theta1` and `control2` the median changes
were within 0.11% at one, four and eight threads. This is a modest improvement
on the measured NPA workloads, not a general speed guarantee. On both NPA
instances the GMP representations of `xMat`, `yVec` and `zMat` matched the
previous release byte for byte after every iteration in the trajectory checks.

## Reproducibility

The [triangular-solve regression](tests/rtrsv_check.cpp) compares the GMP
representation, including low limbs, with independent scalar expressions. It
covers mixed precisions, both substitution directions and the GMP fallback.
The [NT product regression](tests/rgemm_nt_pair_check.cpp) compares output
limbs and padding with scalar GMP at 200, 512 and 1536 requested bits,
including odd-width panels, zero coefficients and the single-column fallback.

On 9 problems (8 from SDPLIB plus `example1`), at 1, 2 and 4 threads with repeated runs, the
default build and the portable build give the same final-state digests as the reference,
sdpa-gmp-omp `bd0e73b` with the read-only digest added (commit 1); so did every intermediate
commit (2 to 10) on the first five problems. The kernels were compared with GMP itself in 105
million cases (51 million in the kernel test, 54 million in the subtraction test) and the
`calF3` shortcut in 4 million comparisons: no difference. To check a build on your own machine:

```bash
bench/repro/repro_check.sh ./sdpa_gmp mine.tsv
python3 bench/repro/compare_digests.py bench/repro/results/ref.tsv mine.tsv
```

The reference digests are those of the bundled `param.sdpa` (256 bits). When you report
results, record the commit of this repository. Because the results are the same, a run can be
reproduced with this repository at any thread count, with or without `-march=native`, and with
sdpa-gmp-omp itself.

Why each change leaves the results unchanged, the full tables and the limits:
[doc/verification.md](doc/verification.md).

## Licence

This is free software, distributed under the GNU General Public License, version 3 or (at your
option) any later version ([LICENSE](LICENSE)). It comes with **no warranty**; see the licence
texts.

| Component | Licence | Where |
|---|---|---|
| Files added by this repository: `mplapack/mpf_kernels.h`, `sdpa_calf3_unit.h`, `tests/mpf_kernels_check.cpp`, `tests/mpf_sub_short_check.cpp`, `tests/calf3_unit_check.cpp`, `bench/repro/` | GNU GPL, version 3 or (at your option) any later version | [LICENSE](LICENSE) and each file's header |
| SDPA sources (`sdpa_*.cpp/.h`) and the other scripts in `bench/` and `tests/` | GNU GPL, version 2 or (at your option) any later version, which allows distribution under version 3 | [COPYING](COPYING) (text of version 2) and each file's header |
| MPLAPACK (`mplapack/`, except `mpf_kernels.h`) | 2-clause BSD | each file's header |
| GMP 6.2.1 (bundled source archive, built by `make`) | GNU LGPL version 3, or GNU GPL version 2 or later | `COPYING*` inside `external/gmp/download/gmp-6.2.1.tar.bz2` |
| SPOOLES 2.2 (bundled source archive) | public domain | inside `external/spooles/download/` |
| SDPLIB test problems (`SDPLIB/`): test data only, not linked into the solver | GNU GPL version 3 | [SDPLIB/LICENSE](SDPLIB/LICENSE) |

`mplapack/mpf_kernels.h` is derived from GMP 6.2.1 (`mpf/mul.c`, `add.c`, `sub.c`, `set.c`,
`neg.c`, copyright the Free Software Foundation). GMP allows that code to be used under the GNU
GPL, version 2 or later; the file uses version 3 or later.

As GPLv2 §2(a) requires, every source file changed here carries a dated notice naming its own
licence; sdpa-gmp-omp's checker (`bash .github/check_notices.sh .`) verifies this. Copyright in
the original code stays with the SDPA Project, Maho Nakata and the sdpa-gmp-omp authors. Changes
to existing files are contributed under the licence of the file they are in.
