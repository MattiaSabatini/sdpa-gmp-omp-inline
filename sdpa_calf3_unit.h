/* NEW FILE (GPLv2 or later), 2026-12-04, sdpa-gmp-omp-inline.
   Distributed under the GNU General Public License, version 2 or (at your option) any later
   version, like the SDPA sources; see COPYING.

   calF3 shortcut for constraint coefficients equal to +1 or -1, used by Newton::calF3 and
   checked against GMP by tests/calf3_unit_check.cpp. */
#ifndef SDPA_CALF3_UNIT_H
#define SDPA_CALF3_UNIT_H

#include <gmpxx.h>
#include "mplapack/mpf_kernels.h"

namespace sdpa {

// A coefficient u = +-1 is stored by GMP as k limbs 0,...,0,1 with exponent 1 (mpf_set_d
// gives k = 2). For such u, GMP 6.2.1 mpf_mul(r, u, v) multiplies by a power of the limb
// base only: with ku = min(k, prec) and vs = min(|vsize|, prec) it returns the top
// min(ku - 1 + vs, prec + 1) limbs of [ku - 1 zero limbs, top vs limbs of v], exponent
// v->_mp_exp, sign sign(u) * sign(v), and zero (exponent 0) when v is zero. unitMul builds
// exactly that result by copying limbs, so every later operation sees the same operand,
// limb for limb, as after the product it replaces. Any other coefficient takes mpf_mul.
static inline int unitCoef(const __mpf_struct *p, int *k) {
#if !MPFK_ENABLED
    (void)p; (void)k;
    return 0;  // the shortcut transcribes GMP 6.2.1 mpf_mul: off wherever the kernels are
#endif
    int n = p->_mp_size < 0 ? -p->_mp_size : p->_mp_size;
    if (n == 0 || p->_mp_exp != 1 || p->_mp_d[n - 1] != 1) {
        return 0;
    }
    for (int i = 0; i < n - 1; ++i) {
        if (p->_mp_d[i] != 0) {
            return 0;
        }
    }
    *k = n;
    return p->_mp_size < 0 ? -1 : 1;
}

static inline void unitMul(__mpf_struct *r, int k, int sgn, const __mpf_struct *v) {
    const mp_size_t prec = r->_mp_prec;
    mp_size_t vs = v->_mp_size < 0 ? -v->_mp_size : v->_mp_size;
    const mp_limb_t *vp = v->_mp_d;
    if (vs > prec) {
        vp += vs - prec;
        vs = prec;
    }
    if (vs == 0) {
        r->_mp_size = 0;
        r->_mp_exp = 0;
        return;
    }
    const mp_size_t ku = k < prec ? k : prec;
    mp_size_t zeros = ku - 1;
    mp_size_t len = zeros + vs;
    if (len > prec + 1) {
        mp_size_t cut = len - (prec + 1);   // drop the lowest limbs: zeros first, then v's
        if (cut <= zeros) {
            zeros -= cut;
        } else {
            vp += cut - zeros;
            vs -= cut - zeros;
            zeros = 0;
        }
        len = prec + 1;
    }
    mp_limb_t *rp = r->_mp_d;
    for (mp_size_t i = 0; i < zeros; ++i) {
        rp[i] = 0;
    }
    for (mp_size_t i = 0; i < vs; ++i) {
        rp[zeros + i] = vp[i];
    }
    r->_mp_exp = v->_mp_exp;
    r->_mp_size = ((v->_mp_size < 0) != (sgn < 0)) ? -(int)len : (int)len;
}

// sum += value2 * z * x   (the order of calF3: (value2 * z) * x)
static inline void f3Term(mpf_class &sum, mpf_class &plu, const mpf_class &value2, int u2, int k2, const mpf_class &z, const mpf_class &x) {
    if (u2 == 0) {
        mpfk::mulf(plu.get_mpf_t(), value2.get_mpf_t(), z.get_mpf_t());
    } else {
        unitMul(plu.get_mpf_t(), k2, u2, z.get_mpf_t());
    }
    mpfk::mulf(plu.get_mpf_t(), plu.get_mpf_t(), x.get_mpf_t());
    mpfk::addf(sum.get_mpf_t(), sum.get_mpf_t(), plu.get_mpf_t());
}

// local_ret += value1 * sum
static inline void f3Close(mpf_class &local_ret, mpf_class &plu, const mpf_class &value1, int u1, int k1, const mpf_class &sum) {
    if (u1 == 0) {
        mpfk::mulf(plu.get_mpf_t(), value1.get_mpf_t(), sum.get_mpf_t());
    } else {
        unitMul(plu.get_mpf_t(), k1, u1, sum.get_mpf_t());
    }
    mpfk::addf(local_ret.get_mpf_t(), local_ret.get_mpf_t(), plu.get_mpf_t());
}

} // namespace sdpa

#endif
