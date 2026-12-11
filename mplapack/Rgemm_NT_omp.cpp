/*
 * Copyright (c) 2008-2024
 *	Nakata, Maho
 * 	All rights reserved.
 *
 * $Id: Rgemm_NT.cpp,v 1.1 2010/12/28 06:13:53 nakatamaho Exp $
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

/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-07-31: zero-skip restored for a future re-enable of its pragmas. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-08-03: inner accumulate uses mpf_mul(templ, temp, A) directly, dropping one redundant mpf_set per flop. Bit-neutral: the dropped mpf_set was exact at equal precision. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-08-04: enable the main-loop OpenMP pragma (it shipped commented out, leaving Rpotrf's trailing update and hence the whole Schur Cholesky serial on this fork). See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-04, sdpa-gmp-omp-inline: the innermost multiply-add calls the inline mpf kernels of mpf_kernels.h, which return what mpf_mul, mpf_add and mpf_sub return. See git log. */
/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-05, sdpa-gmp-omp-inline: alpha * B(j, l) calls the inline mpf kernels; same operations. See git log. */
/* MODIFIED from upstream (BSD 2-clause), 2026-12-12: pair independent NT output columns to reuse A loads. */
#include "mpf_kernels.h"
#include <mpblas_gmp.h>
#include "mplapack_omp_tuning.h"
#ifdef _OPENMP
#include <omp.h>
#endif

void Rgemm_NT_omp(mplapackint m, mplapackint n, mplapackint k, mpf_class alpha, mpf_class *A, mplapackint lda, mpf_class *B, mplapackint ldb, mpf_class beta, mpf_class *C, mplapackint ldc) {
    // Form C := alpha*A*B' + beta*C.
    mplapackint i, j, l;
    mpf_class temp, templ;

    // Scale C by beta: C = alpha * A * B' + beta * C
    // Handle special cases for beta to optimize performance
    if (beta == 0.0) {
        // If beta is 0, set C to zero
        //#pragma omp parallel for collapse(2) schedule(static) private(i, j)
        for (j = 0; j < n; j++) {
            for (i = 0; i < m; i++) {
                C[i + j * ldc] = 0.0;
            }
        }
    } else if (beta != 1.0) {
        // If beta is not 1, scale C by beta
        //#pragma omp parallel for collapse(2) schedule(static) private(i, j)
        for (j = 0; j < n; j++) {
            for (i = 0; i < m; i++) {
                C[i + j * ldc] *= beta;
            }
        }
    }
    // If beta is 1, no scaling is needed

    // Share each A entry across two output columns without splitting a dot
    // product: every C entry still receives its terms in increasing k order.
    // Keep individual columns when pairing would leave the outer team idle.
    if (m >= 32 && k >= 32 && n >= 4
#ifdef _OPENMP
        && (n / 2 >= omp_get_max_threads() || omp_in_parallel())
#endif
    ) {
#pragma omp parallel for schedule(static) if ((double)m * n * k >= MPLAPACK_OMP_MIN_GEMM_WORK && n >= MPLAPACK_OMP_MIN_GEMM_WIDTH && !omp_in_parallel())
        for (mplapackint c = 0; c < n; c += 2) {
            mpf_class b0, b1, prod;
            for (mplapackint z = 0; z < k; ++z) {
                bool on0 = B[c + z * ldb] != 0.0;
                bool on1 = c + 1 < n && B[c + 1 + z * ldb] != 0.0;
                if (on0) {
                    mpfk::set(b0.get_mpf_t(), alpha.get_mpf_t());
                    mpfk::mulf(b0.get_mpf_t(), b0.get_mpf_t(), B[c + z * ldb].get_mpf_t());
                }
                if (on1) {
                    mpfk::set(b1.get_mpf_t(), alpha.get_mpf_t());
                    mpfk::mulf(b1.get_mpf_t(), b1.get_mpf_t(), B[c + 1 + z * ldb].get_mpf_t());
                }
                if (on0 && on1) {
                    for (mplapackint r = 0; r < m; ++r) {
                        auto v = A[r + z * lda].get_mpf_t();
                        auto a0 = C[r + c * ldc].get_mpf_t(), a1 = C[r + (c + 1) * ldc].get_mpf_t();
                        mpfk::mulf(prod.get_mpf_t(), b0.get_mpf_t(), v);
                        mpfk::addf(a0, a0, prod.get_mpf_t());
                        mpfk::mulf(prod.get_mpf_t(), b1.get_mpf_t(), v);
                        mpfk::addf(a1, a1, prod.get_mpf_t());
                    }
                } else if (on0 || on1) {
                    // A zero coefficient or an odd last column: update only the live column.
                    auto b = on0 ? b0.get_mpf_t() : b1.get_mpf_t();
                    auto col = C + (c + !on0) * ldc;
                    for (mplapackint r = 0; r < m; ++r) {
                        mpfk::mulf(prod.get_mpf_t(), b, A[r + z * lda].get_mpf_t());
                        mpfk::addf(col[r].get_mpf_t(), col[r].get_mpf_t(), prod.get_mpf_t());
                    }
                }
            }
        }
        return;
    }

    // Compute alpha * A * B' and add to C: C += alpha * A * B'
    #pragma omp parallel for private(j, l, i, temp, templ) schedule(static) if ((double)m * (double)n * (double)k >= MPLAPACK_OMP_MIN_GEMM_WORK && n >= MPLAPACK_OMP_MIN_GEMM_WIDTH && !omp_in_parallel()) num_threads(omp_get_max_threads() < (int)n ? omp_get_max_threads() : (int)n)
    for (j = 0; j < n; j++) {
        for (l = 0; l < k; l++) {
            if (B[j + l * ldb] != 0.0) {
                mpfk::set(temp.get_mpf_t(), alpha.get_mpf_t());
                mpfk::mulf(temp.get_mpf_t(), temp.get_mpf_t(), B[j + l * ldb].get_mpf_t());
                for (i = 0; i < m; i++) {
                    mpfk::mulf(templ.get_mpf_t(), temp.get_mpf_t(), A[i + l * lda].get_mpf_t());
                    mpfk::addf(C[i + j * ldc].get_mpf_t(), C[i + j * ldc].get_mpf_t(), templ.get_mpf_t());
                }
            }
        }
    }
    return;
}
