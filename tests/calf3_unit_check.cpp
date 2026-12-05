/* NEW FILE (GPLv2 or later), 2026-12-04, sdpa-gmp-omp-inline.
   Distributed under the GNU General Public License, version 2 or (at your option) any later
   version, like the SDPA sources; see COPYING.

   Differential test of calF3's +1/-1 shortcut (sdpa_calf3_unit.h) against the original gmpxx
   sequence of products, for coefficients stored in 1, 2 or prec+1 limbs, at several precisions.
   Build against the bundled GMP, from the top of the tree after make:
     g++ -O2 -I. -Implapack -Iexternal/i/GMP/include tests/calf3_unit_check.cpp external/i/GMP/lib/libgmpxx.a external/i/GMP/lib/libgmp.a -o calf3_unit_check
   usage: calf3_unit_check [cases] */
#include "sdpa_calf3_unit.h"
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace sdpa;

static std::mt19937_64 rng(12345);
static void randf(mpf_class &r, int bits) {
    // random mantissa of full width, random exponent, random sign; sometimes zero or tiny width
    int mode = rng() % 16;
    if (mode == 0) { r = 0; return; }
    static gmp_randstate_t st;
    static bool init = false;
    if (!init) { gmp_randinit_default(st); init = true; }
    mpz_class m; mpz_urandomb(m.get_mpz_t(), st, bits + 64);
    if (mode == 1) m = rng() % 1000 + 1;
    r = m;
    long e = (long)(rng() % 200) - 100 - (bits + 64);
    if (e >= 0) mpf_mul_2exp(r.get_mpf_t(), r.get_mpf_t(), e); else mpf_div_2exp(r.get_mpf_t(), r.get_mpf_t(), -e);
    if (rng() & 1) r = -r;
}
static bool same(const mpf_class &a, const mpf_class &b) {
    const __mpf_struct *p = a.get_mpf_t(), *q = b.get_mpf_t();
    if (p->_mp_size != q->_mp_size) return false;
    if (p->_mp_size == 0) return p->_mp_exp == q->_mp_exp;
    if (p->_mp_exp != q->_mp_exp) return false;
    int n = p->_mp_size < 0 ? -p->_mp_size : p->_mp_size;
    for (int i = 0; i < n; ++i) if (p->_mp_d[i] != q->_mp_d[i]) return false;
    return true;
}

// a unit coefficient in the representation of k limbs 0,...,0,1 (exponent 1)
static void makeUnit(mpf_class &u, int k, int sgn) {
    if (k == 1) { mpf_set_si(u.get_mpf_t(), sgn); return; }
    if (k == 2) { mpf_set_d(u.get_mpf_t(), (double)sgn); return; }
    __mpf_struct *p = u.get_mpf_t();
    for (int i = 0; i < k - 1; ++i) p->_mp_d[i] = 0;
    p->_mp_d[k - 1] = 1; p->_mp_exp = 1; p->_mp_size = sgn * k;
}

int main(int argc, char **argv) {
    long N = argc > 1 ? atol(argv[1]) : 2000000;
    long bad = 0, n = 0;
    for (int bits : {64, 128, 200, 256, 320, 512, 1000}) {
        mpf_set_default_prec(bits);
        mpf_class u, z, x, sum0, lr0, sumA, sumB, lrA, lrB, plu, v;
        int kmax = (int)u.get_mpf_t()->_mp_prec + 1;
        for (long t = 0; t < N / 7; ++t, ++n) {
            randf(z, bits); randf(x, bits); randf(sum0, bits); randf(lr0, bits);
            if (t % 5 == 0) { lr0 = -sum0; mpf_class e; randf(e, bits / 2); mpf_div_2exp(e.get_mpf_t(), e.get_mpf_t(), bits); lr0 += e; }
            int k = 1 + (int)(rng() % 3); if (k > kmax) k = kmax;
            if (t % 97 == 0) k = kmax;
            makeUnit(u, k, (t & 1) ? 1 : -1);
            int kk = 0, us = unitCoef(u.get_mpf_t(), &kk);
            if (us == 0 || kk != k) { printf("unitCoef failed k=%d\n", k); return 2; }
            // term: original gmpxx sequence of calF3
            sumA = sum0; sumB = sum0;
            { plu = u; plu *= z; plu *= x; sumA += plu; }
            f3Term(sumB, plu, u, us, kk, z, x);
            if (!same(sumA, sumB)) { if (bad++ < 5) printf("term differs bits=%d k=%d t=%ld\n", bits, k, t); }
            // close
            lrA = lr0; lrB = lr0;
            { plu = u; plu *= sum0; lrA += plu; }
            f3Close(lrB, plu, u, us, kk, sum0);
            if (!same(lrA, lrB)) { if (bad++ < 5) printf("close differs bits=%d k=%d t=%ld\n", bits, k, t); }
            // non-unit values must not be taken for units
            randf(v, bits);
            int k2;
            if (unitCoef(v.get_mpf_t(), &k2) != 0 && !(v == 1 || v == -1)) { printf("unitCoef false positive\n"); return 2; }
        }
    }
    printf("%ld cases, %ld different\n", n * 2, bad);
    return bad != 0;
}
