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
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-04, sdpa-gmp-omp-inline: right/lower/transpose shares row ranges of B among OpenMP threads; each element keeps its serial sequence of operations. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-05, sdpa-gmp-omp-inline: the scaling by the reciprocal of the diagonal in the threaded branch calls the inline mpf kernels; same operations. See git log. */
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

void Rtrsm(const char *side, const char *uplo, const char *transa, const char *diag, mplapackint const m, mplapackint const n, mpf_class const alpha, mpf_class *a, mplapackint const lda, mpf_class *b, mplapackint const ldb) {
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
    bool lside = Mlsame_gmp(side, "L");
    mplapackint nrowa = 0;
    if (lside) {
        nrowa = m;
    } else {
        nrowa = n;
    }
    bool nounit = Mlsame_gmp(diag, "N");
    bool upper = Mlsame_gmp(uplo, "U");
    //
    mplapackint info = 0;
    if ((!lside) && (!Mlsame_gmp(side, "R"))) {
        info = 1;
    } else if ((!upper) && (!Mlsame_gmp(uplo, "L"))) {
        info = 2;
    } else if ((!Mlsame_gmp(transa, "N")) && (!Mlsame_gmp(transa, "T")) && (!Mlsame_gmp(transa, "C"))) {
        info = 3;
    } else if ((!Mlsame_gmp(diag, "U")) && (!Mlsame_gmp(diag, "N"))) {
        info = 4;
    } else if (m < 0) {
        info = 5;
    } else if (n < 0) {
        info = 6;
    } else if (lda < std::max((mplapackint)1, nrowa)) {
        info = 9;
    } else if (ldb < std::max((mplapackint)1, m)) {
        info = 11;
    }
    if (info != 0) {
        Mxerbla_gmp("Rtrsm ", info);
        return;
    }
    //
    //     Quick return if possible.
    //
    if (m == 0 || n == 0) {
        return;
    }
    //
    //     And when  alpha.eq.zero.
    //
    const mpf_class zero = 0.0;
    mplapackint j = 0;
    mplapackint i = 0;
    if (alpha == zero) {
        for (j = 1; j <= n; j = j + 1) {
            for (i = 1; i <= m; i = i + 1) {
                b[(i - 1) + (j - 1) * ldb] = zero;
            }
        }
        return;
    }
    //
    //     Start the operations.
    //
    const mpf_class one = 1.0;
    mplapackint k = 0;
    mpf_class temp = 0.0;
    mpf_class product_scratch; // scratch for the product; keeps the accumulate off the heap
    if (lside) {
        if (Mlsame_gmp(transa, "N")) {
            //
            //           Form  B := alpha*inv( A )*B.
            //
            if (upper) {
                for (j = 1; j <= n; j = j + 1) {
                    if (alpha != one) {
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (j - 1) * ldb] = alpha * b[(i - 1) + (j - 1) * ldb];
                        }
                    }
                    for (k = m; k >= 1; k = k - 1) {
                        if (b[(k - 1) + (j - 1) * ldb] != zero) {
                            if (nounit) {
                                b[(k - 1) + (j - 1) * ldb] = b[(k - 1) + (j - 1) * ldb] / a[(k - 1) + (k - 1) * lda];
                            }
                            for (i = 1; i <= k - 1; i = i + 1) {
                                mpfk::mulf(product_scratch.get_mpf_t(), b[(k - 1) + (j - 1) * ldb].get_mpf_t(), a[(i - 1) + (k - 1) * lda].get_mpf_t());
                                mpfk::subf(b[(i - 1) + (j - 1) * ldb].get_mpf_t(), b[(i - 1) + (j - 1) * ldb].get_mpf_t(), product_scratch.get_mpf_t());
                            }
                        }
                    }
                }
            } else {
                for (j = 1; j <= n; j = j + 1) {
                    if (alpha != one) {
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (j - 1) * ldb] = alpha * b[(i - 1) + (j - 1) * ldb];
                        }
                    }
                    for (k = 1; k <= m; k = k + 1) {
                        if (b[(k - 1) + (j - 1) * ldb] != zero) {
                            if (nounit) {
                                b[(k - 1) + (j - 1) * ldb] = b[(k - 1) + (j - 1) * ldb] / a[(k - 1) + (k - 1) * lda];
                            }
                            for (i = k + 1; i <= m; i = i + 1) {
                                mpfk::mulf(product_scratch.get_mpf_t(), b[(k - 1) + (j - 1) * ldb].get_mpf_t(), a[(i - 1) + (k - 1) * lda].get_mpf_t());
                                mpfk::subf(b[(i - 1) + (j - 1) * ldb].get_mpf_t(), b[(i - 1) + (j - 1) * ldb].get_mpf_t(), product_scratch.get_mpf_t());
                            }
                        }
                    }
                }
            }
        } else {
            //
            //           Form  B := alpha*inv( A**T )*B.
            //
            if (upper) {
                for (j = 1; j <= n; j = j + 1) {
                    for (i = 1; i <= m; i = i + 1) {
                        temp = alpha * b[(i - 1) + (j - 1) * ldb];
                        for (k = 1; k <= i - 1; k = k + 1) {
                            mpfk::mulf(product_scratch.get_mpf_t(), a[(k - 1) + (i - 1) * lda].get_mpf_t(), b[(k - 1) + (j - 1) * ldb].get_mpf_t());
                            mpfk::subf(temp.get_mpf_t(), temp.get_mpf_t(), product_scratch.get_mpf_t());
                        }
                        if (nounit) {
                            temp = temp / a[(i - 1) + (i - 1) * lda];
                        }
                        b[(i - 1) + (j - 1) * ldb] = temp;
                    }
                }
            } else {
                for (j = 1; j <= n; j = j + 1) {
                    for (i = m; i >= 1; i = i - 1) {
                        temp = alpha * b[(i - 1) + (j - 1) * ldb];
                        for (k = i + 1; k <= m; k = k + 1) {
                            mpfk::mulf(product_scratch.get_mpf_t(), a[(k - 1) + (i - 1) * lda].get_mpf_t(), b[(k - 1) + (j - 1) * ldb].get_mpf_t());
                            mpfk::subf(temp.get_mpf_t(), temp.get_mpf_t(), product_scratch.get_mpf_t());
                        }
                        if (nounit) {
                            temp = temp / a[(i - 1) + (i - 1) * lda];
                        }
                        b[(i - 1) + (j - 1) * ldb] = temp;
                    }
                }
            }
        }
    } else {
        if (Mlsame_gmp(transa, "N")) {
            //
            //           Form  B := alpha*B*inv( A ).
            //
            if (upper) {
                for (j = 1; j <= n; j = j + 1) {
                    if (alpha != one) {
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (j - 1) * ldb] = alpha * b[(i - 1) + (j - 1) * ldb];
                        }
                    }
                    for (k = 1; k <= j - 1; k = k + 1) {
                        if (a[(k - 1) + (j - 1) * lda] != zero) {
                            for (i = 1; i <= m; i = i + 1) {
                                mpfk::mulf(product_scratch.get_mpf_t(), a[(k - 1) + (j - 1) * lda].get_mpf_t(), b[(i - 1) + (k - 1) * ldb].get_mpf_t());
                                mpfk::subf(b[(i - 1) + (j - 1) * ldb].get_mpf_t(), b[(i - 1) + (j - 1) * ldb].get_mpf_t(), product_scratch.get_mpf_t());
                            }
                        }
                    }
                    if (nounit) {
                        temp = one / a[(j - 1) + (j - 1) * lda];
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (j - 1) * ldb] = temp * b[(i - 1) + (j - 1) * ldb];
                        }
                    }
                }
            } else {
                for (j = n; j >= 1; j = j - 1) {
                    if (alpha != one) {
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (j - 1) * ldb] = alpha * b[(i - 1) + (j - 1) * ldb];
                        }
                    }
                    for (k = j + 1; k <= n; k = k + 1) {
                        if (a[(k - 1) + (j - 1) * lda] != zero) {
                            for (i = 1; i <= m; i = i + 1) {
                                mpfk::mulf(product_scratch.get_mpf_t(), a[(k - 1) + (j - 1) * lda].get_mpf_t(), b[(i - 1) + (k - 1) * ldb].get_mpf_t());
                                mpfk::subf(b[(i - 1) + (j - 1) * ldb].get_mpf_t(), b[(i - 1) + (j - 1) * ldb].get_mpf_t(), product_scratch.get_mpf_t());
                            }
                        }
                    }
                    if (nounit) {
                        temp = one / a[(j - 1) + (j - 1) * lda];
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (j - 1) * ldb] = temp * b[(i - 1) + (j - 1) * ldb];
                        }
                    }
                }
            }
        } else {
            //
            //           Form  B := alpha*B*inv( A**T ).
            //
            if (upper) {
                for (k = n; k >= 1; k = k - 1) {
                    if (nounit) {
                        temp = one / a[(k - 1) + (k - 1) * lda];
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (k - 1) * ldb] = temp * b[(i - 1) + (k - 1) * ldb];
                        }
                    }
                    for (j = 1; j <= k - 1; j = j + 1) {
                        if (a[(j - 1) + (k - 1) * lda] != zero) {
                            temp = a[(j - 1) + (k - 1) * lda];
                            for (i = 1; i <= m; i = i + 1) {
                                mpfk::mulf(product_scratch.get_mpf_t(), temp.get_mpf_t(), b[(i - 1) + (k - 1) * ldb].get_mpf_t());
                                mpfk::subf(b[(i - 1) + (j - 1) * ldb].get_mpf_t(), b[(i - 1) + (j - 1) * ldb].get_mpf_t(), product_scratch.get_mpf_t());
                            }
                        }
                    }
                    if (alpha != one) {
                        for (i = 1; i <= m; i = i + 1) {
                            b[(i - 1) + (k - 1) * ldb] = alpha * b[(i - 1) + (k - 1) * ldb];
                        }
                    }
                }
            } else {
                // Row i of B is updated only from row i itself and from a, so contiguous row
                // ranges are shared out; each element keeps its serial sequence of operations,
                // and the result does not depend on the number of threads.
                const double trsm_work = (double)m * (double)n * (double)n / 2.0;
#pragma omp parallel if (trsm_work >= MPLAPACK_OMP_MIN_GEMM_WORK && m >= 2 && omp_get_max_threads() > 1 && !omp_in_parallel())
                {
                    mpf_class temp_t, scratch_t;
                    const int nt = omp_get_num_threads(), tid = omp_get_thread_num();
                    const mplapackint i0 = 1 + (mplapackint)((long long)m * tid / nt);
                    const mplapackint i1 = (mplapackint)((long long)m * (tid + 1) / nt);
                    for (mplapackint kk = 1; kk <= n; kk = kk + 1) {
                        if (nounit) {
                            temp_t = one / a[(kk - 1) + (kk - 1) * lda];
                            for (mplapackint ii = i0; ii <= i1; ii = ii + 1) {
                                mpfk::mulf(b[(ii - 1) + (kk - 1) * ldb].get_mpf_t(), temp_t.get_mpf_t(), b[(ii - 1) + (kk - 1) * ldb].get_mpf_t());
                            }
                        }
                        for (mplapackint jj = kk + 1; jj <= n; jj = jj + 1) {
                            if (a[(jj - 1) + (kk - 1) * lda] != zero) {
                                temp_t = a[(jj - 1) + (kk - 1) * lda];
                                for (mplapackint ii = i0; ii <= i1; ii = ii + 1) {
                                    mpfk::mulf(scratch_t.get_mpf_t(), temp_t.get_mpf_t(), b[(ii - 1) + (kk - 1) * ldb].get_mpf_t());
                                    mpfk::subf(b[(ii - 1) + (jj - 1) * ldb].get_mpf_t(), b[(ii - 1) + (jj - 1) * ldb].get_mpf_t(), scratch_t.get_mpf_t());
                                }
                            }
                        }
                        if (alpha != one) {
                            for (mplapackint ii = i0; ii <= i1; ii = ii + 1) {
                                b[(ii - 1) + (kk - 1) * ldb] = alpha * b[(ii - 1) + (kk - 1) * ldb];
                            }
                        }
                    }
                }
            }
        }
    }
    //
    //     End of Rtrsm .
    //
}
