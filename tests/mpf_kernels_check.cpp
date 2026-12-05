/* NEW FILE (GPLv2 or later), 2026-12-04, sdpa-gmp-omp-inline.
   Distributed under the GNU General Public License, version 2 or (at your option) any later
   version, like the SDPA sources; see COPYING.

   Check mpfk::mulf/addf/subf against GMP's mpf_mul/mpf_add/mpf_sub: same size, exponent and
   limbs on adversarial operands (near-equal exponents, runs of 0 and ~0 limbs, cancellation,
   zeros, both signs, every aliasing pattern), at several precisions.
   Build against the bundled GMP, from the top of the tree after make:
     g++ -O2 -march=native -Implapack -Iexternal/i/GMP/include tests/mpf_kernels_check.cpp external/i/GMP/lib/libgmp.a -o mpf_kernels_check
   usage: mpf_kernels_check [cases_per_precision] */
#include "mpf_kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static mp_limb_t limb(int style) {
    switch (style) {
    case 0: return rnd();
    case 1: return 0;
    case 2: return ~(mp_limb_t)0;
    case 3: return 1;
    case 4: return (mp_limb_t)1 << 63;
    default: return rnd() & 0xff;
    }
}

/* fill f with a random normalized value of up to prec+1 limbs */
static void randf(mpf_t f, int maxlimbs, mp_exp_t ebase) {
    int n = (int)(rnd() % (maxlimbs + 2));          /* 0..maxlimbs+1 */
    if (n > maxlimbs + 1) n = maxlimbs + 1;
    if (n == 0 || rnd() % 16 == 0) { f->_mp_size = 0; f->_mp_exp = 0; return; }
    int style = (int)(rnd() % 6);
    for (int i = 0; i < n; ++i) {
        int s = rnd() % 3 == 0 ? (int)(rnd() % 6) : style;
        f->_mp_d[i] = limb(s);
    }
    if (f->_mp_d[n - 1] == 0) f->_mp_d[n - 1] = (rnd() % 2) ? 1 : rnd() | 1;
    f->_mp_size = (rnd() % 2) ? n : -n;
    f->_mp_exp = ebase + (mp_exp_t)(rnd() % 5) - 2;
}

/* make v close to u: same leading limbs, then a perturbation (exercises the ediff<=1 paths) */
static void nearf(mpf_t v, const mpf_t u, int maxlimbs) {
    int un = u->_mp_size < 0 ? -u->_mp_size : u->_mp_size;
    if (un == 0) { randf(v, maxlimbs, 0); return; }
    int vn = 1 + (int)(rnd() % (maxlimbs + 1));
    for (int i = 0; i < vn; ++i) {
        int k = un - vn + i;
        v->_mp_d[i] = k >= 0 ? u->_mp_d[k] : limb((int)(rnd() % 6));
    }
    int mode = (int)(rnd() % 6);
    if (mode == 0 && vn >= 1) v->_mp_d[vn - 1] -= 1;                 /* x+1 000 vs x fff */
    if (mode == 1) for (int i = 0; i < vn - 1; ++i) v->_mp_d[i] = ~(mp_limb_t)0;
    if (mode == 2) v->_mp_d[(int)(rnd() % vn)] ^= (mp_limb_t)1 << (rnd() % 64);
    if (mode == 3) for (int i = 0; i < vn - 1; ++i) v->_mp_d[i] = 0;
    if (v->_mp_d[vn - 1] == 0) v->_mp_d[vn - 1] = ~(mp_limb_t)0;
    v->_mp_size = (rnd() % 4 == 0) ? -(u->_mp_size < 0 ? -vn : vn) : (u->_mp_size < 0 ? -vn : vn);
    v->_mp_exp = u->_mp_exp - (mp_exp_t)(rnd() % 2);
    if (mode == 4) {   /* 1 000.. vs 0 fff.. with ediff == 1 */
        v->_mp_exp = u->_mp_exp - 1;
        for (int i = 0; i < vn; ++i) v->_mp_d[i] = ~(mp_limb_t)0;
    }
}

static bool same(const mpf_t a, const mpf_t b) {
    if (a->_mp_size != b->_mp_size) return false;
    if (a->_mp_size == 0) return a->_mp_exp == b->_mp_exp;
    if (a->_mp_exp != b->_mp_exp) return false;
    int n = a->_mp_size < 0 ? -a->_mp_size : a->_mp_size;
    return memcmp(a->_mp_d, b->_mp_d, n * sizeof(mp_limb_t)) == 0;
}

static void copyf(mpf_t d, const mpf_t s) {      /* exact copy of the representation */
    int n = s->_mp_size < 0 ? -s->_mp_size : s->_mp_size;
    memcpy(d->_mp_d, s->_mp_d, n * sizeof(mp_limb_t));
    d->_mp_size = s->_mp_size;
    d->_mp_exp = s->_mp_exp;
}

int main(int argc, char **argv) {
    long cases = argc > 1 ? atol(argv[1]) : 200000;
    /* 64 to 960 bits: precisions of 2 to 16 limbs, every size the kernels handle; 1000 bits
       (17 limbs) checks the fallback to the GMP functions. */
    const int bits[] = {64, 128, 192, 200, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1000};
    long total = 0, bad = 0;
    for (int bi = 0; bi < (int)(sizeof bits / sizeof bits[0]); ++bi) {
        mpf_t u, v, rg, rk, ug, uk, vg, vk;
        mpf_init2(u, bits[bi]); mpf_init2(v, bits[bi]);
        mpf_init2(rg, bits[bi]); mpf_init2(rk, bits[bi]);
        mpf_init2(ug, bits[bi]); mpf_init2(uk, bits[bi]);
        mpf_init2(vg, bits[bi]); mpf_init2(vk, bits[bi]);
        int P = (int)u->_mp_prec;
        for (long c = 0; c < cases; ++c) {
            randf(u, P, 0);
            if (rnd() % 2) nearf(v, u, P); else randf(v, P, (mp_exp_t)(rnd() % 9) - 4);
            for (int op = 0; op < 3; ++op) {
                for (int alias = 0; alias < 4; ++alias) {
                    ++total;
                    bool ok;
                    if (alias == 0) {            /* r distinct */
                        if (op == 0) { mpf_mul(rg, u, v); mpfk::mulf(rk, u, v); }
                        if (op == 1) { mpf_add(rg, u, v); mpfk::addf(rk, u, v); }
                        if (op == 2) { mpf_sub(rg, u, v); mpfk::subf(rk, u, v); }
                        ok = same(rg, rk);
                    } else if (alias == 1) {     /* r == u */
                        copyf(ug, u); copyf(uk, u);
                        if (op == 0) { mpf_mul(ug, ug, v); mpfk::mulf(uk, uk, v); }
                        if (op == 1) { mpf_add(ug, ug, v); mpfk::addf(uk, uk, v); }
                        if (op == 2) { mpf_sub(ug, ug, v); mpfk::subf(uk, uk, v); }
                        ok = same(ug, uk);
                    } else if (alias == 2) {     /* r == v */
                        copyf(vg, v); copyf(vk, v);
                        if (op == 0) { mpf_mul(vg, u, vg); mpfk::mulf(vk, u, vk); }
                        if (op == 1) { mpf_add(vg, u, vg); mpfk::addf(vk, u, vk); }
                        if (op == 2) { mpf_sub(vg, u, vg); mpfk::subf(vk, u, vk); }
                        ok = same(vg, vk);
                    } else {                     /* u == v */
                        if (op == 0) { mpf_mul(rg, u, u); mpfk::mulf(rk, u, u); }
                        if (op == 1) { mpf_add(rg, u, u); mpfk::addf(rk, u, u); }
                        if (op == 2) { mpf_sub(rg, u, u); mpfk::subf(rk, u, u); }
                        ok = same(rg, rk);
                    }
                    if (!ok && ++bad <= 10)
                        fprintf(stderr, "DIFF bits=%d op=%d alias=%d usize=%d uexp=%ld vsize=%d vexp=%ld\n", bits[bi], op, alias,
                                u->_mp_size, (long)u->_mp_exp, v->_mp_size, (long)v->_mp_exp);
                }
            }
        }
        /* operands wider than the result: exercises the truncations GMP applies to them */
        {
            mpf_t U, V;
            mpf_init2(U, 2 * bits[bi] + 64); mpf_init2(V, 2 * bits[bi] + 64);
            int P2 = (int)U->_mp_prec;
            for (long c = 0; c < cases / 2; ++c) {
                randf(U, P2, 0);
                if (rnd() % 2) nearf(V, U, P2); else randf(V, P2, (mp_exp_t)(rnd() % 9) - 4);
                for (int op = 0; op < 3; ++op) {
                    for (int alias = 0; alias < 2; ++alias) {
                        mpf_srcptr a = U, b = alias ? U : V;
                        ++total;
                        if (op == 0) { mpf_mul(rg, a, b); mpfk::mulf(rk, a, b); }
                        if (op == 1) { mpf_add(rg, a, b); mpfk::addf(rk, a, b); }
                        if (op == 2) { mpf_sub(rg, a, b); mpfk::subf(rk, a, b); }
                        if (!same(rg, rk) && ++bad <= 10)
                            fprintf(stderr, "DIFF wide bits=%d op=%d alias=%d\n", bits[bi], op, alias);
                    }
                }
            }
            mpf_clear(U); mpf_clear(V);
        }
        mpf_clear(u); mpf_clear(v); mpf_clear(rg); mpf_clear(rk);
        mpf_clear(ug); mpf_clear(uk); mpf_clear(vg); mpf_clear(vk);
    }
    printf("%ld cases, %ld different\n", total, bad);
    return bad != 0;
}
