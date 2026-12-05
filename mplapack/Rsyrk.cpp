/*
 * Copyright (c) 2008-2021
 *      Nakata, Maho
 *      All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 *
 */

/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-08-03: per-flop gmpxx heap temporary (__gmp_temp = mpf_init2+mpf_clear) removed by accumulating through a function-scope product_scratch scratch. Bit-neutral only while every mpf_class shares one precision (verified: this fork has no explicit-precision construction). See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-04, sdpa-gmp-omp-inline: the innermost multiply-add calls the inline mpf kernels of mpf_kernels.h, which return what mpf_mul, mpf_add and mpf_sub return. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-04, sdpa-gmp-omp-inline: lower/no-transpose shares the columns of C among OpenMP threads; each element keeps its serial sequence of operations. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-05, sdpa-gmp-omp-inline: alpha * a(j, l) calls the inline mpf kernels; same operations. See git log. */
#include "mpf_kernels.h"
#include <mpblas_gmp.h>
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_num_threads() { return 1; }
static inline int omp_get_thread_num() { return 0; }
static inline int omp_in_parallel() { return 0; }
#endif
#include "mplapack_omp_tuning.h"

void Rsyrk(const char *uplo, const char *trans, mplapackint const n, mplapackint const k, mpf_class const alpha, mpf_class *a, mplapackint const lda, mpf_class const beta, mpf_class *c, mplapackint const ldc) {
    //
    //  -- Reference BLAS level3 routine --
    //  -- Reference BLAS is a software package provided by Univ. of Tennessee,    --
    //  -- Univ. of California Berkeley, Univ. of Colorado Denver and NAG Ltd..--
    //
    //     .. Scalar Arguments ..
    //     ..
    //     .. Array Arguments ..
    //     ..
    //
    //  =====================================================================
    //
    //     .. External Functions ..
    //     ..
    //     .. External Subroutines ..
    //     ..
    //     .. Intrinsic Functions ..
    //     ..
    //     .. Local Scalars ..
    //     ..
    //     .. Parameters ..
    //     ..
    //
    //     Test the input parameters.
    //
    mplapackint nrowa = 0;
    if (Mlsame_gmp(trans, "N")) {
        nrowa = n;
    } else {
        nrowa = k;
    }
    bool upper = Mlsame_gmp(uplo, "U");
    //
    mplapackint info = 0;
    if ((!upper) && (!Mlsame_gmp(uplo, "L"))) {
        info = 1;
    } else if ((!Mlsame_gmp(trans, "N")) && (!Mlsame_gmp(trans, "T")) && (!Mlsame_gmp(trans, "C"))) {
        info = 2;
    } else if (n < 0) {
        info = 3;
    } else if (k < 0) {
        info = 4;
    } else if (lda < std::max((mplapackint)1, nrowa)) {
        info = 7;
    } else if (ldc < std::max((mplapackint)1, n)) {
        info = 10;
    }
    if (info != 0) {
        Mxerbla_gmp("Rsyrk ", info);
        return;
    }
    //
    //     Quick return if possible.
    //
    const mpf_class zero = 0.0;
    const mpf_class one = 1.0;
    if ((n == 0) || (((alpha == zero) || (k == 0)) && (beta == one))) {
        return;
    }
    //
    //     And when  alpha.eq.zero.
    //
    mplapackint j = 0;
    mplapackint i = 0;
    if (alpha == zero) {
        if (upper) {
            if (beta == zero) {
                for (j = 1; j <= n; j = j + 1) {
                    for (i = 1; i <= j; i = i + 1) {
                        c[(i - 1) + (j - 1) * ldc] = zero;
                    }
                }
            } else {
                for (j = 1; j <= n; j = j + 1) {
                    for (i = 1; i <= j; i = i + 1) {
                        c[(i - 1) + (j - 1) * ldc] = beta * c[(i - 1) + (j - 1) * ldc];
                    }
                }
            }
        } else {
            if (beta == zero) {
                for (j = 1; j <= n; j = j + 1) {
                    for (i = j; i <= n; i = i + 1) {
                        c[(i - 1) + (j - 1) * ldc] = zero;
                    }
                }
            } else {
                for (j = 1; j <= n; j = j + 1) {
                    for (i = j; i <= n; i = i + 1) {
                        c[(i - 1) + (j - 1) * ldc] = beta * c[(i - 1) + (j - 1) * ldc];
                    }
                }
            }
        }
        return;
    }
    //
    //     Start the operations.
    //
    mplapackint l = 0;
    mpf_class temp = 0.0;
    mpf_class product_scratch; // scratch for the product; keeps the accumulate off the heap
    if (Mlsame_gmp(trans, "N")) {
        //
        //        Form  C := alpha*A*A**T + beta*C.
        //
        if (upper) {
            for (j = 1; j <= n; j = j + 1) {
                if (beta == zero) {
                    for (i = 1; i <= j; i = i + 1) {
                        c[(i - 1) + (j - 1) * ldc] = zero;
                    }
                } else if (beta != one) {
                    for (i = 1; i <= j; i = i + 1) {
                        c[(i - 1) + (j - 1) * ldc] = beta * c[(i - 1) + (j - 1) * ldc];
                    }
                }
                for (l = 1; l <= k; l = l + 1) {
                    if (a[(j - 1) + (l - 1) * lda] != zero) {
                        mpfk::mulf(temp.get_mpf_t(), alpha.get_mpf_t(), a[(j - 1) + (l - 1) * lda].get_mpf_t());
                        for (i = 1; i <= j; i = i + 1) {
                            mpfk::mulf(product_scratch.get_mpf_t(), temp.get_mpf_t(), a[(i - 1) + (l - 1) * lda].get_mpf_t());
                            mpfk::addf(c[(i - 1) + (j - 1) * ldc].get_mpf_t(), c[(i - 1) + (j - 1) * ldc].get_mpf_t(), product_scratch.get_mpf_t());
                        }
                    }
                }
            }
        } else {
            // Column j of C is written by iteration j alone and every iteration reads only a,
            // so the columns are shared out; each element keeps its serial sequence of
            // operations, and the result does not depend on the number of threads.
            const double syrk_work = (double)n * (double)n * (double)k / 2.0;
#pragma omp parallel if (syrk_work >= MPLAPACK_OMP_MIN_GEMM_WORK && n >= MPLAPACK_OMP_MIN_GEMM_WIDTH && omp_get_max_threads() > 1 && !omp_in_parallel())
            {
                mpf_class temp_t, scratch_t;
#pragma omp for schedule(dynamic, 1)
                for (mplapackint jj = 1; jj <= n; jj = jj + 1) {
                    if (beta == zero) {
                        for (mplapackint ii = jj; ii <= n; ii = ii + 1) {
                            c[(ii - 1) + (jj - 1) * ldc] = zero;
                        }
                    } else if (beta != one) {
                        for (mplapackint ii = jj; ii <= n; ii = ii + 1) {
                            c[(ii - 1) + (jj - 1) * ldc] = beta * c[(ii - 1) + (jj - 1) * ldc];
                        }
                    }
                    for (mplapackint ll = 1; ll <= k; ll = ll + 1) {
                        if (a[(jj - 1) + (ll - 1) * lda] != zero) {
                            mpfk::mulf(temp_t.get_mpf_t(), alpha.get_mpf_t(), a[(jj - 1) + (ll - 1) * lda].get_mpf_t());
                            for (mplapackint ii = jj; ii <= n; ii = ii + 1) {
                                mpfk::mulf(scratch_t.get_mpf_t(), temp_t.get_mpf_t(), a[(ii - 1) + (ll - 1) * lda].get_mpf_t());
                                mpfk::addf(c[(ii - 1) + (jj - 1) * ldc].get_mpf_t(), c[(ii - 1) + (jj - 1) * ldc].get_mpf_t(), scratch_t.get_mpf_t());
                            }
                        }
                    }
                }
            }
        }
    } else {
        //
        //        Form  C := alpha*A**T*A + beta*C.
        //
        if (upper) {
            for (j = 1; j <= n; j = j + 1) {
                for (i = 1; i <= j; i = i + 1) {
                    temp = zero;
                    for (l = 1; l <= k; l = l + 1) {
                        mpfk::mulf(product_scratch.get_mpf_t(), a[(l - 1) + (i - 1) * lda].get_mpf_t(), a[(l - 1) + (j - 1) * lda].get_mpf_t());
                        mpfk::addf(temp.get_mpf_t(), temp.get_mpf_t(), product_scratch.get_mpf_t());
                    }
                    if (beta == zero) {
                        c[(i - 1) + (j - 1) * ldc] = alpha * temp;
                    } else {
                        c[(i - 1) + (j - 1) * ldc] = alpha * temp + beta * c[(i - 1) + (j - 1) * ldc];
                    }
                }
            }
        } else {
            for (j = 1; j <= n; j = j + 1) {
                for (i = j; i <= n; i = i + 1) {
                    temp = zero;
                    for (l = 1; l <= k; l = l + 1) {
                        mpfk::mulf(product_scratch.get_mpf_t(), a[(l - 1) + (i - 1) * lda].get_mpf_t(), a[(l - 1) + (j - 1) * lda].get_mpf_t());
                        mpfk::addf(temp.get_mpf_t(), temp.get_mpf_t(), product_scratch.get_mpf_t());
                    }
                    if (beta == zero) {
                        c[(i - 1) + (j - 1) * ldc] = alpha * temp;
                    } else {
                        c[(i - 1) + (j - 1) * ldc] = alpha * temp + beta * c[(i - 1) + (j - 1) * ldc];
                    }
                }
            }
        }
    }
    //
    //     End of Rsyrk .
    //
}
