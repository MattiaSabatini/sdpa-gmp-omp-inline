/* NEW FILE (GPLv3 or later), 2026-12-04, sdpa-gmp-omp-inline.

   Inline mpf_mul, mpf_add and mpf_sub for the small precisions SDPA-GMP uses.

   Each function follows the corresponding GMP 6.2.1 routine (mpf/mul.c, mpf/add.c, mpf/sub.c,
   mpf/set.c, mpf/neg.c) branch for branch: the same operand truncation, the same cases and the
   same result size and exponent, so the result is the same mpf value, limb for limb. What
   changes is only the cost around the arithmetic: no call into the shared library, no
   temporary allocation, and the limb loops (copy, add, subtract, negate, multiply) are written
   inline for a few limbs. Above MPFK_MAX_LIMBS of precision the GMP functions are called.

   The kernels are compiled in only against the GMP release they transcribe (6.2.1, the one
   bundled in external/gmp), with 64-bit limbs and a compiler that has unsigned __int128.
   With any other GMP the three functions call mpf_mul, mpf_add and mpf_sub, so the results
   never depend on this file. tests/mpf_kernels_check.cpp compares the kernels with the GMP
   they are linked against; after it passes on another GMP release, MPFK_FORCE=1 enables them.

   Derived from GMP 6.2.1, mpf/mul.c, mpf/add.c, mpf/sub.c, mpf/set.c and mpf/neg.c:
     Copyright 1993, 1994, 1996, 2001, 2005, 2019 Free Software Foundation, Inc. (mul.c)
     Copyright 1993, 1994, 1996, 2000, 2001, 2005 Free Software Foundation, Inc. (add.c)
     Copyright 1993-1996, 1999-2002, 2004, 2005, 2011, 2014 Free Software Foundation, Inc. (sub.c)
     Copyright 1993-1995, 2001, 2004 Free Software Foundation, Inc. (set.c)
     Copyright 1993-1995, 2001 Free Software Foundation, Inc. (neg.c)
   GMP is distributed under the GNU LGPL version 3 or the GNU General Public License version 2
   or later; this file uses the latter, in version 3. It is free software: you can redistribute
   it and/or modify it under the terms of the GNU General Public License as published by the
   Free Software Foundation, either version 3 of the License, or (at your option) any later
   version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
   without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
   See LICENSE. */
#ifndef MPF_KERNELS_H
#define MPF_KERNELS_H

#include <gmp.h>

#if defined(MPFK_FORCE) && MPFK_FORCE
#define MPFK_VERSION_OK 1
#elif __GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR == 2 && __GNU_MP_VERSION_PATCHLEVEL == 1
#define MPFK_VERSION_OK 1
#else
#define MPFK_VERSION_OK 0
#endif
#if MPFK_VERSION_OK && defined(__SIZEOF_INT128__) && GMP_LIMB_BITS == 64 && !defined(MPFK_DISABLE)
#define MPFK_ENABLED 1
#else
#define MPFK_ENABLED 0
#endif

namespace mpfk {

#if MPFK_ENABLED
enum { MPFK_MAX_LIMBS = 16 };
typedef unsigned __int128 u128;

/* ---- limb loops (exact integer operations, as the mpn functions they replace) ---- */
static inline void copy_incr(mp_limb_t *d, const mp_limb_t *s, mp_size_t n) {
    for (mp_size_t i = 0; i < n; ++i) d[i] = s[i];
}
static inline void zero(mp_limb_t *d, mp_size_t n) {
    for (mp_size_t i = 0; i < n; ++i) d[i] = 0;
}
static inline mp_limb_t add_n(mp_limb_t *r, const mp_limb_t *a, const mp_limb_t *b, mp_size_t n) {
    mp_limb_t c = 0;
    for (mp_size_t i = 0; i < n; ++i) {
        u128 t = (u128)a[i] + b[i] + c;
        r[i] = (mp_limb_t)t;
        c = (mp_limb_t)(t >> 64);
    }
    return c;
}
/* a has an limbs, b has bn <= an limbs */
static inline mp_limb_t add(mp_limb_t *r, const mp_limb_t *a, mp_size_t an, const mp_limb_t *b, mp_size_t bn) {
    mp_limb_t c = add_n(r, a, b, bn);
    for (mp_size_t i = bn; i < an; ++i) {
        mp_limb_t s = a[i] + c;
        c = s < c;
        r[i] = s;
    }
    return c;
}
static inline mp_limb_t sub_nc(mp_limb_t *r, const mp_limb_t *a, const mp_limb_t *b, mp_size_t n, mp_limb_t cin) {
    mp_limb_t c = cin;
    for (mp_size_t i = 0; i < n; ++i) {
        mp_limb_t ai = a[i], bi = b[i];
        mp_limb_t d = ai - bi;
        mp_limb_t b1 = ai < bi;
        mp_limb_t e = d - c;
        mp_limb_t b2 = d < c;
        r[i] = e;
        c = b1 | b2;
    }
    return c;
}
static inline mp_limb_t sub_n(mp_limb_t *r, const mp_limb_t *a, const mp_limb_t *b, mp_size_t n) {
    return sub_nc(r, a, b, n, 0);
}
static inline mp_limb_t sub(mp_limb_t *r, const mp_limb_t *a, mp_size_t an, const mp_limb_t *b, mp_size_t bn) {
    mp_limb_t c = sub_n(r, a, b, bn);
    for (mp_size_t i = bn; i < an; ++i) {
        mp_limb_t ai = a[i];
        r[i] = ai - c;
        c = ai < c;
    }
    return c;
}
static inline mp_limb_t sub_1(mp_limb_t *r, const mp_limb_t *a, mp_size_t n, mp_limb_t b) {
    mp_limb_t c = b;
    for (mp_size_t i = 0; i < n; ++i) {
        mp_limb_t ai = a[i];
        r[i] = ai - c;
        c = ai < c;
    }
    return c;
}
static inline void decr_u(mp_limb_t *p, mp_limb_t incr) {   /* MPN_DECR_U: no borrow out */
    mp_limb_t x = *p;
    *p = x - incr;
    if (x < incr)
        while ((*++p)-- == 0) {}
}
/* mpn_neg: r = -s mod B^n; returns 0 if s is zero, else 1 */
static inline mp_limb_t neg(mp_limb_t *r, const mp_limb_t *s, mp_size_t n) {
    while (*s == 0) {
        *r = 0;
        if (!--n) return 0;
        ++s; ++r;
    }
    *r = -*s;
    for (mp_size_t i = 1; i < n; ++i) r[i] = ~s[i];
    return 1;
}
/* full product of u (un limbs) and v (vn limbs), un >= vn >= 1; returns the top limb */
static inline mp_limb_t mul(mp_limb_t *r, const mp_limb_t *u, mp_size_t un, const mp_limb_t *v, mp_size_t vn) {
    mp_limb_t c = 0;
    for (mp_size_t i = 0; i < un; ++i) {
        u128 t = (u128)u[i] * v[0] + c;
        r[i] = (mp_limb_t)t;
        c = (mp_limb_t)(t >> 64);
    }
    r[un] = c;
    for (mp_size_t j = 1; j < vn; ++j) {
        c = 0;
        mp_limb_t vj = v[j];
        for (mp_size_t i = 0; i < un; ++i) {
            u128 t = (u128)u[i] * vj + r[i + j] + c;
            r[i + j] = (mp_limb_t)t;
            c = (mp_limb_t)(t >> 64);
        }
        r[un + j] = c;
    }
    return r[un + vn - 1];
}

/* ---- fixed-size limb loops for the common case (P known at compile time, fully unrolled) ---- */
enum { MPFK_FAST_MIN = 2, MPFK_FAST_MAX = 10 };

/* full N x N product, row by row */
template <int N>
static inline __attribute__((always_inline)) void mul_rows(mp_limb_t *r, const mp_limb_t *u, const mp_limb_t *v) {
    mp_limb_t c = 0;
#pragma GCC unroll 16
    for (int i = 0; i < N; ++i) {
        u128 t = (u128)u[i] * v[0] + c;
        r[i] = (mp_limb_t)t;
        c = (mp_limb_t)(t >> 64);
    }
    r[N] = c;
#pragma GCC unroll 16
    for (int j = 1; j < N; ++j) {
        c = 0;
#pragma GCC unroll 16
        for (int i = 0; i < N; ++i) {
            u128 t = (u128)u[i] * v[j] + r[i + j] + c;
            r[i + j] = (mp_limb_t)t;
            c = (mp_limb_t)(t >> 64);
        }
        r[N + j] = c;
    }
}

#if defined(__x86_64__) && defined(__ADX__) && defined(__BMI2__)
/* 5 x 5 limbs (256-bit precision) with mulx and two carry chains, adox for the low halves and
   adcx for the high halves, one row at a time on a window of six limbs held in registers. The
   window plus u * v[j] is below B^6, and the high half of a limb product is at most B - 2, so
   neither chain carries out of the window. The product is the same integer as mul_rows<5>. */
#define MPFK_ADX_ROW(VJ, W0, W1, W2, W3, W4, W5)                                                   \
    do {                                                                                        \
        mp_limb_t lo_, hi_, z_;                                                                 \
        __asm__("xorl %k[z], %k[z]\n\t"                                                         \
                "mulx 0(%[u]), %[lo], %[hi]\n\t"                                                \
                "adox %[lo], %[w0]\n\t"                                                         \
                "adcx %[hi], %[w1]\n\t"                                                         \
                "mulx 8(%[u]), %[lo], %[hi]\n\t"                                                \
                "adox %[lo], %[w1]\n\t"                                                         \
                "adcx %[hi], %[w2]\n\t"                                                         \
                "mulx 16(%[u]), %[lo], %[hi]\n\t"                                               \
                "adox %[lo], %[w2]\n\t"                                                         \
                "adcx %[hi], %[w3]\n\t"                                                         \
                "mulx 24(%[u]), %[lo], %[hi]\n\t"                                               \
                "adox %[lo], %[w3]\n\t"                                                         \
                "adcx %[hi], %[w4]\n\t"                                                         \
                "mulx 32(%[u]), %[lo], %[hi]\n\t"                                               \
                "adox %[lo], %[w4]\n\t"                                                         \
                "adcx %[hi], %[w5]\n\t"                                                         \
                "adox %[z], %[w5]"                                                              \
                : [w0] "+r"(W0), [w1] "+r"(W1), [w2] "+r"(W2), [w3] "+r"(W3), [w4] "+r"(W4),     \
                  [w5] "+r"(W5), [lo] "=&r"(lo_), [hi] "=&r"(hi_), [z] "=&r"(z_)                 \
                : [u] "r"(u), "d"(VJ)                                                           \
                : "cc", "memory");                                                              \
    } while (0)

template <>
inline __attribute__((always_inline)) void mul_rows<5>(mp_limb_t *r, const mp_limb_t *u, const mp_limb_t *v) {
    mp_limb_t r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0;
    MPFK_ADX_ROW(v[0], r0, r1, r2, r3, r4, r5);
    MPFK_ADX_ROW(v[1], r1, r2, r3, r4, r5, r6);
    MPFK_ADX_ROW(v[2], r2, r3, r4, r5, r6, r7);
    MPFK_ADX_ROW(v[3], r3, r4, r5, r6, r7, r8);
    MPFK_ADX_ROW(v[4], r4, r5, r6, r7, r8, r9);
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4;
    r[5] = r5; r[6] = r6; r[7] = r7; r[8] = r8; r[9] = r9;
}
#undef MPFK_ADX_ROW
#endif

/* mpf_mul's result when both operands have P limbs: the top P + 1 limbs of the product,
   which start one limb lower when the product's top limb is zero */
template <int P>
static inline __attribute__((always_inline)) void mul_full(mpf_ptr r, const mp_limb_t *up, const mp_limb_t *vp, mp_exp_t exp, bool negative) {
    mp_limb_t t[2 * P];
    mul_rows<P>(t, up, vp);
    mp_limb_t *rd = r->_mp_d;
    if (t[2 * P - 1] != 0) {
#pragma GCC unroll 16
        for (int i = 0; i <= P; ++i) rd[i] = t[P - 1 + i];
        r->_mp_exp = exp;
    } else {
#pragma GCC unroll 16
        for (int i = 0; i <= P; ++i) rd[i] = t[P - 2 + i];
        r->_mp_exp = exp - 1;
    }
    r->_mp_size = negative ? -(P + 1) : (P + 1);
}

/* mpf_add's general case when both operands fill the precision: u has P limbs, v has P - ediff
   limbs aligned with u's low end (0 <= ediff < P).  Writes P limbs plus the carry limb. */
template <int P>
static inline __attribute__((always_inline)) mp_limb_t add_full(mp_limb_t *rp, const mp_limb_t *up, const mp_limb_t *vp, mp_size_t ediff) {
    mp_limb_t t[P];
    mp_limb_t c = 0;
    const mp_size_t nv = P - ediff;
#pragma GCC unroll 16
    for (int i = 0; i < P; ++i) {
        u128 s = (u128)up[i] + (i < nv ? vp[i] : 0) + c;
        t[i] = (mp_limb_t)s;
        c = (mp_limb_t)(s >> 64);
    }
#pragma GCC unroll 16
    for (int i = 0; i < P; ++i) rp[i] = t[i];
    rp[P] = c;
    return c;
}

/* mpf_sub's general case when both operands fill the precision (Q = prec + 1 limbs) and
   ediff >= 2: t = u - v, v aligned with u's low end; returns the size after stripping high
   zero limbs, and lowers *exp accordingly. */
template <int Q>
static inline __attribute__((always_inline)) mp_size_t sub_full(mp_limb_t *rp, const mp_limb_t *up, const mp_limb_t *vp, mp_size_t ediff, mp_exp_t *exp) {
    mp_limb_t t[Q];
    mp_limb_t c = 0;
    const mp_size_t nv = Q - ediff;
#pragma GCC unroll 16
    for (int i = 0; i < Q; ++i) {
        mp_limb_t a = up[i], b = i < nv ? vp[i] : 0;
        mp_limb_t d = a - b;
        mp_limb_t b1 = a < b;
        mp_limb_t e = d - c;
        c = b1 | (d < c);
        t[i] = e;
    }
    mp_size_t rsize = Q;
    while (rsize != 0 && t[rsize - 1] == 0) {
        rsize--;
        (*exp)--;
    }
    for (mp_size_t i = 0; i < rsize; ++i) rp[i] = t[i];
    return rsize;
}

#define MPFK_DISPATCH(P, CALL)                                        \
    switch (P) {                                                      \
    case 2: CALL(2); break;  case 3: CALL(3); break;                  \
    case 4: CALL(4); break;  case 5: CALL(5); break;                  \
    case 6: CALL(6); break;  case 7: CALL(7); break;                  \
    case 8: CALL(8); break;  case 9: CALL(9); break;                  \
    case 10: CALL(10); break;                                         \
    default: break;                                                   \
    }

/* ---- mpf operations ---- */
static inline void set(mpf_ptr r, mpf_srcptr u) {            /* mpf/set.c */
    mp_size_t prec = r->_mp_prec + 1;
    mp_size_t size = u->_mp_size;
    mp_size_t asize = size < 0 ? -size : size;
    mp_limb_t *rp = r->_mp_d;
    const mp_limb_t *up = u->_mp_d;
    if (asize > prec) {
        up += asize - prec;
        asize = prec;
    }
    r->_mp_exp = u->_mp_exp;
    r->_mp_size = size >= 0 ? asize : -asize;
    copy_incr(rp, up, asize);
}

static inline void neg_f(mpf_ptr r, mpf_srcptr u) {          /* mpf/neg.c */
    mp_size_t size = -u->_mp_size;
    if (r != u) {
        mp_size_t prec = r->_mp_prec + 1;
        mp_size_t asize = size < 0 ? -size : size;
        mp_limb_t *rp = r->_mp_d;
        const mp_limb_t *up = u->_mp_d;
        if (asize > prec) {
            up += asize - prec;
            asize = prec;
        }
        copy_incr(rp, up, asize);
        r->_mp_exp = u->_mp_exp;
        size = size >= 0 ? asize : -asize;
    }
    r->_mp_size = size;
}

static inline void mulf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v) {   /* mpf/mul.c */
    mp_size_t prec = r->_mp_prec;
    if (prec > MPFK_MAX_LIMBS) { mpf_mul(r, u, v); return; }
    mp_limb_t tbuf[2 * MPFK_MAX_LIMBS + 2];
    mp_limb_t *tp = tbuf;
    mp_size_t sign_product, rsize, adj;
    mp_limb_t cy_limb;
    mp_size_t usize = u->_mp_size, vsize = v->_mp_size;
    sign_product = (u == v) ? 0 : (usize ^ vsize);
    usize = usize < 0 ? -usize : usize;
    vsize = vsize < 0 ? -vsize : vsize;
    const mp_limb_t *up = u->_mp_d, *vp = v->_mp_d;
    if (usize > prec) { up += usize - prec; usize = prec; }
    if (vsize > prec) { vp += vsize - prec; vsize = prec; }
    if (usize == 0 || vsize == 0) {
        r->_mp_size = 0;
        r->_mp_exp = 0;
        return;
    }
    if (usize == prec && vsize == prec && prec >= MPFK_FAST_MIN && prec <= MPFK_FAST_MAX) {
        /* both operands fill the precision: the result has prec + 1 limbs, taken from a fixed
           place in the product (constant indices, so the limbs can stay in registers) */
        const mp_exp_t exp = u->_mp_exp + v->_mp_exp;
#define MPFK_MUL(P) mul_full<P>(r, up, vp, exp, sign_product < 0)
        MPFK_DISPATCH(prec, MPFK_MUL)
#undef MPFK_MUL
        return;
    }
    rsize = usize + vsize;
    cy_limb = usize >= vsize ? mpn_mul(tp, up, usize, vp, vsize) : mpn_mul(tp, vp, vsize, up, usize);
    adj = cy_limb == 0;
    rsize -= adj;
    prec++;
    if (rsize > prec) {
        tp += rsize - prec;
        rsize = prec;
    }
    copy_incr(r->_mp_d, tp, rsize);
    r->_mp_exp = u->_mp_exp + v->_mp_exp - adj;
    r->_mp_size = sign_product >= 0 ? rsize : -rsize;
}

static inline void subf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v);

static inline void addf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v) {   /* mpf/add.c */
    if (r->_mp_prec > MPFK_MAX_LIMBS) { mpf_add(r, u, v); return; }
    const mp_limb_t *up, *vp;
    mp_limb_t *rp;
    mp_limb_t tp[MPFK_MAX_LIMBS + 2];
    mp_size_t usize, vsize, rsize, prec, ediff;
    mp_exp_t uexp;
    mp_limb_t cy;
    int negate;

    usize = u->_mp_size;
    vsize = v->_mp_size;
    if (usize == 0) {
        if (r != v) set(r, v);
        return;
    }
    if (vsize == 0) {
        if (r != u) set(r, u);
        return;
    }
    if ((usize ^ vsize) < 0) {
        __mpf_struct v_negated;
        v_negated._mp_prec = v->_mp_prec;
        v_negated._mp_size = -vsize;
        v_negated._mp_exp = v->_mp_exp;
        v_negated._mp_d = v->_mp_d;
        subf(r, u, &v_negated);
        return;
    }
    negate = usize < 0;
    if (u->_mp_exp < v->_mp_exp) {
        mpf_srcptr t = u; u = v; v = t;
        usize = u->_mp_size;
        vsize = v->_mp_size;
    }
    usize = usize < 0 ? -usize : usize;
    vsize = vsize < 0 ? -vsize : vsize;
    up = u->_mp_d;
    vp = v->_mp_d;
    rp = r->_mp_d;
    prec = r->_mp_prec;
    uexp = u->_mp_exp;
    ediff = u->_mp_exp - v->_mp_exp;
    /* common case: both operands fill the precision, so GMP's truncations leave u with prec
       limbs and v with prec - ediff, and the "uuuu / v" branch with size 0 applies */
    if (usize >= prec && vsize + ediff >= prec && ediff < prec && prec >= MPFK_FAST_MIN && prec <= MPFK_FAST_MAX) {
        up += usize - prec;
        vp += vsize + ediff - prec;
        cy = 0;
#define MPFK_ADD(P) cy = add_full<P>(rp, up, vp, ediff)
        MPFK_DISPATCH(prec, MPFK_ADD)
#undef MPFK_ADD
        rsize = prec + cy;
        r->_mp_size = negate ? -rsize : rsize;
        r->_mp_exp = uexp + cy;
        return;
    }
    if (usize > prec) { up += usize - prec; usize = prec; }
    if (vsize + ediff > prec) { vp += vsize + ediff - prec; vsize = prec - ediff; }
    if (ediff >= prec) {
        if (rp != up) copy_incr(rp, up, usize);
        rsize = usize;
    } else {
        if (usize > ediff) {
            if (vsize + ediff <= usize) {
                mp_size_t size = usize - ediff - vsize;
                copy_incr(tp, up, size);
                cy = add(tp + size, up + size, usize - size, vp, vsize);
                rsize = usize;
            } else {
                mp_size_t size = vsize + ediff - usize;
                copy_incr(tp, vp, size);
                cy = add(tp + size, up, usize, vp + size, usize - ediff);
                rsize = vsize + ediff;
            }
        } else {
            mp_size_t size = vsize + ediff - usize;
            copy_incr(tp, vp, vsize);
            zero(tp + vsize, ediff - usize);
            copy_incr(tp + size, up, usize);
            cy = 0;
            rsize = size + usize;
        }
        copy_incr(rp, tp, rsize);
        rp[rsize] = cy;
        rsize += cy;
        uexp += cy;
    }
    r->_mp_size = negate ? -rsize : rsize;
    r->_mp_exp = uexp;
}

static inline void subf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v) {   /* mpf/sub.c */
    if (r->_mp_prec > MPFK_MAX_LIMBS) { mpf_sub(r, u, v); return; }
    const mp_limb_t *up, *vp;
    mp_limb_t *rp;
    mp_limb_t tp[MPFK_MAX_LIMBS + 2];
    mp_size_t usize, vsize, rsize, prec, ediff;
    mp_exp_t exp;
    int negate;

    usize = u->_mp_size;
    vsize = v->_mp_size;
    if (usize == 0) {
        neg_f(r, v);
        return;
    }
    if (vsize == 0) {
        if (r != u) set(r, u);
        return;
    }
    if ((usize ^ vsize) < 0) {
        __mpf_struct v_negated;
        v_negated._mp_prec = v->_mp_prec;
        v_negated._mp_size = -vsize;
        v_negated._mp_exp = v->_mp_exp;
        v_negated._mp_d = v->_mp_d;
        addf(r, u, &v_negated);
        return;
    }
    negate = usize < 0;
    if (u->_mp_exp < v->_mp_exp) {
        mpf_srcptr t = u; u = v; v = t;
        negate ^= 1;
        usize = u->_mp_size;
        vsize = v->_mp_size;
    }
    usize = usize < 0 ? -usize : usize;
    vsize = vsize < 0 ? -vsize : vsize;
    up = u->_mp_d;
    vp = v->_mp_d;
    rp = r->_mp_d;
    prec = r->_mp_prec + 1;
    exp = u->_mp_exp;
    ediff = exp - v->_mp_exp;

    /* common case: both operands fill the precision, GMP reaches its general case (for
       ediff == 0 the leading limbs differ by more than 1 after ordering; for ediff == 1 the
       "1 000 / 0 fff" pattern is absent) and the lowest kept limbs are nonzero; then GMP
       subtracts v, aligned with u's low end, over prec limbs and strips high zero limbs */
    /* u may also have prec - 1 limbs (an addf result without carry): GMP's general case then
       subtracts as if u had one more, zero, limb at its low end, provided u's own lowest limb is
       nonzero; ux holds that extended copy, and the low-limb test below looks past its zero */
    mp_limb_t ux[MPFK_MAX_LIMBS + 2];
    const mp_limb_t *ulow = up;
    if (usize == prec - 1 && ediff < prec && vsize + ediff >= prec && up[0] != 0
        && prec - 1 >= MPFK_FAST_MIN && prec - 1 <= MPFK_FAST_MAX) {
        ux[0] = 0;
        copy_incr(ux + 1, up, usize);
        up = ux;
        usize = prec;
        ulow = ux + 1;
    }
    if (ediff < prec && usize >= prec && vsize + ediff >= prec
        && prec - 1 >= MPFK_FAST_MIN && prec - 1 <= MPFK_FAST_MAX) {
        const mp_limb_t *fu = up, *fv = vp;
        mp_size_t fus = usize, fvs = vsize;
        int fneg = negate;
        bool ok = true;
        if (ediff == 0) {
            mp_limb_t a = up[usize - 1], b = vp[vsize - 1];
            if (a == b) {
                ok = false;
            } else {
                if (a < b) {
                    fu = vp; fv = up; fus = vsize; fvs = usize;
                    fneg ^= 1;
                    mp_limb_t t = a; a = b; b = t;
                }
                if (a == b + 1) ok = false;
            }
        } else if (ediff == 1) {
            if (!(up[usize - 1] != 1 || vp[vsize - 1] != ~(mp_limb_t)0 || (usize >= 2 && up[usize - 2] != 0)))
                ok = false;
        }
        if (ok) {
            fu += fus - prec;
            fv += fvs + ediff - prec;
            const mp_limb_t fu0 = fu == ux ? ulow[0] : fu[0], fv0 = fv == ux ? ulow[0] : fv[0];
            if (fu0 != 0 && fv0 != 0) {
                rsize = 0;
#define MPFK_SUB(P) rsize = sub_full<P + 1>(rp, fu, fv, ediff, &exp)
                MPFK_DISPATCH(prec - 1, MPFK_SUB)
#undef MPFK_SUB
                negate = fneg;
                goto done;
            }
        }
    }

    if (up == ux) {   /* the extension did not lead to the fast path: back to u as it is */
        up = ulow;
        usize = prec - 1;
    }
    if (ediff <= 1) {
        if (ediff == 0) {
            while (up[usize - 1] == vp[vsize - 1]) {
                usize--;
                vsize--;
                exp--;
                if (usize == 0) {
                    negate ^= 1;
                    goto cancellation;
                }
                if (vsize == 0) {
                    vp = up;
                    vsize = usize;
                    goto cancellation;
                }
            }
            if (up[usize - 1] < vp[vsize - 1]) {
                const mp_limb_t *tptr = up; up = vp; vp = tptr;
                mp_size_t ts = usize; usize = vsize; vsize = ts;
                negate ^= 1;
            }
            if (up[usize - 1] != vp[vsize - 1] + 1)
                goto general_case;
            usize--;
            vsize--;
            exp--;
        } else {
            if (up[usize - 1] != 1 || vp[vsize - 1] != ~(mp_limb_t)0 || (usize >= 2 && up[usize - 2] != 0))
                goto general_case;
            usize--;
            exp--;
        }
        while (vsize != 0 && usize != 0 && up[usize - 1] == 0 && vp[vsize - 1] == ~(mp_limb_t)0) {
            usize--;
            vsize--;
            exp--;
        }
        if (usize == 0) {
            while (vsize != 0 && vp[vsize - 1] == ~(mp_limb_t)0) {
                vsize--;
                exp--;
            }
        } else if (usize > prec - 1) {
            up += usize - (prec - 1);
            usize = prec - 1;
        }
        if (vsize > prec - 1) {
            vp += vsize - (prec - 1);
            vsize = prec - 1;
        }
        {
            mp_limb_t cy_limb;
            if (vsize == 0) {
                copy_incr(tp, up, usize);
                tp[usize] = 1;
                rsize = usize + 1;
                exp++;
                goto normalized;
            }
            if (usize == 0) {
                cy_limb = neg(tp, vp, vsize);
                rsize = vsize;
            } else if (usize >= vsize) {
                mp_size_t size = usize - vsize;
                copy_incr(tp, up, size);
                cy_limb = sub_n(tp + size, up + size, vp, vsize);
                rsize = usize;
            } else {
                mp_size_t size = vsize - usize;
                cy_limb = neg(tp, vp, size);
                cy_limb = sub_nc(tp + size, up, vp + size, usize, cy_limb);
                rsize = vsize;
            }
            if (cy_limb == 0) {
                tp[rsize] = 1;
                rsize++;
                exp++;
                goto normalized;
            }
            goto normalize;
        }
    }

general_case:
    if (usize > prec) { up += usize - prec; usize = prec; }
    if (vsize + ediff > prec) { vp += vsize + ediff - prec; vsize = prec - ediff; }
    if (ediff >= prec) {
        if (rp != up) copy_incr(rp, up, usize);
        rsize = usize;
        goto done;
    }
    for (;;) {
        if (vsize == 0) {
            copy_incr(rp, up, usize);
            rsize = usize;
            goto done;
        }
        if (vp[0] != 0) break;
        vp++, vsize--;
    }
    for (;;) {
        if (usize == 0) {
            copy_incr(rp, vp, vsize);
            rsize = vsize;
            negate ^= 1;
            goto done;
        }
        if (up[0] != 0) break;
        up++, usize--;
    }
    if (usize > ediff) {
        if (ediff == 0) {
            if (usize >= vsize) {
                mp_size_t size = usize - vsize;
                copy_incr(tp, up, size);
                sub_n(tp + size, up + size, vp, vsize);
                rsize = usize;
            } else {
                mp_size_t size = vsize - usize;
                neg(tp, vp, size);
                sub_nc(tp + size, up, vp + size, usize, 1);
                rsize = vsize;
            }
        } else {
            if (vsize + ediff <= usize) {
                mp_size_t size = usize - ediff - vsize;
                copy_incr(tp, up, size);
                sub(tp + size, up + size, usize - size, vp, vsize);
                rsize = usize;
            } else {
                mp_size_t size;
                rsize = vsize + ediff;
                size = rsize - usize;
                neg(tp, vp, size);
                sub(tp + size, up, usize, vp + size, usize - ediff);
                decr_u(tp + size, 1);
            }
        }
    } else {
        mp_size_t size = vsize + ediff - usize, i;
        neg(tp, vp, vsize);
        for (i = vsize; i < size; i++) tp[i] = ~(mp_limb_t)0;
        sub_1(tp + size, up, usize, 1);
        rsize = size + usize;
    }
normalize:
    while (rsize != 0 && tp[rsize - 1] == 0) {
        rsize--;
        exp--;
    }
normalized:
    copy_incr(rp, tp, rsize);
    goto done;

cancellation:
    while (vsize != 0 && vp[vsize - 1] == 0) {
        vsize--;
        exp--;
    }
    if (vsize > prec) {
        vp += vsize - prec;
        vsize = prec;
    }
    copy_incr(rp, vp, vsize);
    rsize = vsize;

done:
    if (rsize == 0) {
        r->_mp_size = 0;
        r->_mp_exp = 0;
    } else {
        r->_mp_size = negate ? -rsize : rsize;
        r->_mp_exp = exp;
    }
}


#else /* !MPFK_ENABLED: the GMP functions themselves */

static inline void mulf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v) { mpf_mul(r, u, v); }
static inline void addf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v) { mpf_add(r, u, v); }
static inline void subf(mpf_ptr r, mpf_srcptr u, mpf_srcptr v) { mpf_sub(r, u, v); }
static inline void set(mpf_ptr r, mpf_srcptr u) { mpf_set(r, u); }
static inline void neg_f(mpf_ptr r, mpf_srcptr u) { mpf_neg(r, u); }

#endif /* MPFK_ENABLED */

} // namespace mpfk

#endif
