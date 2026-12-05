/* NEW FILE (GPLv2 or later), 2026-12-05, sdpa-gmp-omp-inline.
   Distributed under the GNU General Public License, version 2 or (at your option) any later
   version, like the SDPA sources; see COPYING.

   Check mpfk::subf and mpfk::addf against mpf_sub and mpf_add when one operand has prec limbs
   and the other prec + 1 (the form of an addf result without carry minus a product), with
   near-equal exponents and leading limbs, zero and all-ones limbs, both signs and both orders.
   Build against the bundled GMP, from the top of the tree after make:
     g++ -O2 -march=native -Implapack -Iexternal/i/GMP/include tests/mpf_sub_short_check.cpp external/i/GMP/lib/libgmp.a -o mpf_sub_short_check */
#include "mpf_kernels.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
static uint64_t rs = 88172645463325252ULL;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static mp_limb_t limb() { switch (rnd() % 8) { case 0: return 0; case 1: return ~(mp_limb_t)0; case 2: return 1; default: return rnd(); } }
static bool same(const mpf_t a, const mpf_t b) {
    if (a->_mp_size != b->_mp_size) return false;
    if (a->_mp_size == 0) return a->_mp_exp == b->_mp_exp;
    if (a->_mp_exp != b->_mp_exp) return false;
    int n = a->_mp_size < 0 ? -a->_mp_size : a->_mp_size;
    return memcmp(a->_mp_d, b->_mp_d, n * sizeof(mp_limb_t)) == 0;
}
int main() {
    long total = 0, bad = 0, fastish = 0;
    for (int P = 2; P <= 10; ++P) {
        mpf_t u, v, g, k;
        mpf_init2(u, 64 * P - 1); mpf_init2(v, 64 * P - 1); mpf_init2(g, 64 * P - 1); mpf_init2(k, 64 * P - 1);
        int prec = u->_mp_prec;
        for (long c = 0; c < 3000000; ++c) {
            int un = prec - (rnd() % 4 == 0 ? (int)(rnd() % 2) : 0);   /* mostly prec limbs */
            int vn = prec + 1 - (rnd() % 4 == 0 ? (int)(rnd() % 3) : 0);
            for (int i = 0; i < un; ++i) u->_mp_d[i] = limb();
            for (int i = 0; i < vn; ++i) v->_mp_d[i] = limb();
            int ediff = (int)(rnd() % 8) - (rnd() % 3 == 0);
            if (rnd() % 3 == 0) {                 /* near-equal leading limbs */
                int m = un < vn ? un : vn;
                for (int i = 1; i <= m && i <= 2; ++i) v->_mp_d[vn - i] = u->_mp_d[un - i];
                if (rnd() % 2) v->_mp_d[vn - 1] += (rnd() % 3) - 1;
                if (rnd() % 4 == 0) { u->_mp_d[un - 1] = 1; if (un > 1) u->_mp_d[un - 2] = 0; for (int i = 0; i < vn; ++i) v->_mp_d[i] = ~(mp_limb_t)0; ediff = 1; }
            }
            if (u->_mp_d[un - 1] == 0) u->_mp_d[un - 1] = 1;
            if (v->_mp_d[vn - 1] == 0) v->_mp_d[vn - 1] = 7;
            u->_mp_size = rnd() % 2 ? un : -un; v->_mp_size = rnd() % 2 ? vn : -vn;
            u->_mp_exp = 3; v->_mp_exp = 3 - ediff;
            if (rnd() % 2) { mpf_t t; *t = *u; *u = *v; *v = *t; }   /* both orders */
            for (int op = 0; op < 2; ++op) {
                mpf_set(g, u); mpf_set(k, u);
                /* exact copies (mpf_set may truncate): copy the representation */
                int n = u->_mp_size < 0 ? -u->_mp_size : u->_mp_size;
                memcpy(g->_mp_d, u->_mp_d, n * 8); memcpy(k->_mp_d, u->_mp_d, n * 8);
                g->_mp_size = k->_mp_size = u->_mp_size; g->_mp_exp = k->_mp_exp = u->_mp_exp;
                if (op == 0) { mpf_sub(g, g, v); mpfk::subf(k, k, v); } else { mpf_add(g, g, v); mpfk::addf(k, k, v); }
                ++total; if (!same(g, k)) ++bad;
            }
            fastish += (un == prec && vn == prec + 1);
        }
    }
    printf("%ld cases (%ld with prec / prec+1 limbs), %ld different\n", total, fastish, bad);
}
