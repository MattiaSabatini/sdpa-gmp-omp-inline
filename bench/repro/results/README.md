# Raw results

Measured on 2026-12-05 on an Intel Core i7-1065G7 (4 cores / 8 threads), Ubuntu 20.04 under
WSL2, GCC 9.4, the bundled GMP 6.2.1. Every solver was built from source with
`./configure --enable-openmp=yes` and `make` (the portable build adds `--disable-march-native`).
All problems are SDPLIB instances from `SDPLIB/data/` plus the bundled `example1`, solved with
the bundled `param.sdpa` (256 bits).

Build labels:

- `sdpa-gmp-omp` = Canonical111/sdpa-gmp-omp `bd0e73b`, the base of this repository;
- `c01` … `c10` = commits 1 to 10 of this repository, each built on its own; `c01` is
  sdpa-gmp-omp `bd0e73b` plus the read-only digest;
- `default` and `portable` = the final code, with and without `-march=native`.

| File | What it holds | Produced by |
|---|---|---|
| `ref.tsv` | Reproducibility battery of `c01` (the reference): problem, threads, repeat, iterations, phase, seconds, final-state digest | `bench/repro/repro_check.sh` |
| `final.tsv`, `portable.tsv` | The same battery for the default and the portable build; every digest equals `ref.tsv` | `bench/repro/repro_check.sh` |
| `intermediate/c02.tsv` … `intermediate/c10.tsv` | Quick battery (`QUICK=1`: `control1`, `theta1`, `truss5`, `hinf1`, `qap5`) of commits 2 to 10 | `bench/repro/repro_check.sh` |
| `full_solves.tsv` | Full solves of `sdpa-gmp-omp`, `default` and `portable` at 1 and 4 threads, interleaved rounds: problem, build, threads, round, wall and user seconds, iterations, phase, digest (`none` for `sdpa-gmp-omp`, which has no digest) | shell loop (see below) |
| `per_commit.tsv` | Full solves of `c01` … `c10` at 1 and 4 threads, interleaved rounds, same columns | shell loop (see below) |

The timing loops were plain shell loops: each round runs every build once per problem and
thread count, in rotating order, one-thread runs pinned to one core and four-thread runs to four
distinct physical cores. To reproduce comparable numbers on your machine, use
`bench/repro/speed_bench.sh`, which does the same and prints minima and medians.
