/*
 * Copyright (c) 2010-2025
 *	Nakata, Maho
 * 	All rights reserved.
 *
 * $Id: Raxpy.cpp,v 1.11 2010/08/07 05:50:09 nakatamaho Exp $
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

/*
Based on http://www.netlib.org/blas/daxpy.f
*/

/* MODIFIED from upstream (BSD 2-clause; this file is BSD-licensed MPLAPACK, not GPL -- the original copyright notice above is retained and the change is recorded here), 2026-12-05, sdpa-gmp-omp-inline: the product and the sum per element call the inline mpf kernels of mpf_kernels.h, with one scratch at the precision of dx instead of a temporary per element; same operations. See git log. */
#include <mpblas_gmp.h>
#include "mpf_kernels.h"
#ifdef _OPENMP
#include <omp.h>
#endif

void Raxpy_omp(mplapackint n, mpf_class da, mpf_class *dx, mplapackint incx, mpf_class *dy, mplapackint incy) {
    mplapackint ix = 0;
    mplapackint iy = 0;

    if (n <= 0)
        return;
    if (da == 0.0)
        return;

    if (incx < 0)
        ix = (-n + 1) * incx;
    if (incy < 0)
        iy = (-n + 1) * incy;

    // One scratch for the products, at the precision that temp = dx[i] gave them (that of
    // dx); an element of another precision takes the original statements.
    struct Scratch {
        __mpf_struct s;
        explicit Scratch(mp_bitcnt_t bits) { mpf_init2(&s, bits); }
        ~Scratch() { mpf_clear(&s); }
    } scratch(mpf_get_prec(dx[0].get_mpf_t()));
    __mpf_struct &temp = scratch.s;

    if (incx == 1 && incy == 1) {
#ifdef _OPENMP
//#pragma omp parallel
#endif
        {
#ifdef _OPENMP
//#pragma omp for
#endif
            for (mplapackint i = 0; i < n; i++) {
                if (dx[i].get_mpf_t()->_mp_prec != temp._mp_prec) {   // temp = dx[i] takes dx[i]'s precision
                    mpf_class t = dx[i];
                    t *= da;
                    dy[i] += t;
                    continue;
                }
                mpfk::set(&temp, dx[i].get_mpf_t());
                mpfk::mulf(&temp, &temp, da.get_mpf_t());
                mpfk::addf(dy[i].get_mpf_t(), dy[i].get_mpf_t(), &temp);
            }
        }
    } else {
        for (mplapackint i = 0; i < n; i++) {
            if (dx[ix].get_mpf_t()->_mp_prec != temp._mp_prec) {
                mpf_class t = dx[ix];
                t *= da;
                dy[iy] += t;
            } else {
                mpfk::set(&temp, dx[ix].get_mpf_t());
                mpfk::mulf(&temp, &temp, da.get_mpf_t());
                mpfk::addf(dy[iy].get_mpf_t(), dy[iy].get_mpf_t(), &temp);
            }
            ix += incx;
            iy += incy;
        }
    }
}
