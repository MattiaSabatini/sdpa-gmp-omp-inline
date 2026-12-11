/* Distributed under the GNU General Public License, version 3 or later; see LICENSE.
   NEW FILE (GPLv3 or later), 2026-12-11: check the lower-triangular solve against
   the original gmpxx expressions, including the low limbs and unused vector entries. */
#include <mpblas_gmp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void reference(int n, const mpf_class *a, int ld, mpf_class *x,
                      int stride, bool transposed, bool unit) {
    const int start = stride < 0 ? (1 - n) * stride : 0;
    mpf_class temp;
    for (int step = 0; step < n; ++step) {
        int j = transposed ? n - 1 - step : step;
        const mpf_class *column = a + j * ld;
        mpf_class &xj = x[start + j * stride];
        if (transposed) {
            temp = xj;
            for (int i = n - 1; i > j; --i)
                temp = temp - column[i] * x[start + i * stride];
            if (!unit) temp = temp / column[j];
            xj = temp;
        } else if (xj != 0) {
            if (!unit) xj = xj / column[j];
            temp = xj;
            for (int i = j + 1; i < n; ++i) {
                mpf_class &xi = x[start + i * stride];
                xi = xi - temp * column[i];
            }
        }
    }
}

static void fill(mpf_class &v, int seed, int bits, bool mixed) {
    v.set_prec(mixed && seed % 3 != 2 ? (seed % 3 == 0 ? 128 : 512) : bits);
    mpf_set_si(v.get_mpf_t(), seed % 11 ? (seed * 19) % 53 - 26 : 0);
    mpf_div_ui(v.get_mpf_t(), v.get_mpf_t(), (seed % 17) * 2 + 3);
    if (seed % 7 == 0) mpf_mul_2exp(v.get_mpf_t(), v.get_mpf_t(), 45);
    if (seed % 3 == 0) mpf_div_2exp(v.get_mpf_t(), v.get_mpf_t(), 61);
}

static bool exact(mpf_srcptr x, mpf_srcptr y) {
    return x->_mp_prec == y->_mp_prec && x->_mp_size == y->_mp_size &&
           x->_mp_exp == y->_mp_exp &&
           std::memcmp(x->_mp_d, y->_mp_d, sizeof(mp_limb_t) * std::abs(x->_mp_size)) == 0;
}

int main() {
    int cases = 0, elements = 0;
    for (int bits : {64, 128, 200, 256, 512, 1024, 1536}) {
        mpf_set_default_prec(bits);
        for (int n : {0, 1, 7, 32, 65}) for (bool mixed : {false, true})
        for (bool transposed : {false, true}) for (bool unit : {false, true})
        for (int stride : {1, 2, -1}) {
            const int ld = n + 3;
            std::vector<mpf_class> a(ld * (n + 1)), x(2 * n + 5), ref(x.size());
            for (size_t i = 0; i < a.size(); ++i) fill(a[i], i + 4, bits, mixed);
            for (int j = 0; j < n; ++j) a[j + j * ld] = 2 + j % 5;
            for (size_t i = 0; i < x.size(); ++i) {
                fill(x[i], i + 8, bits, mixed);
                fill(ref[i], i + 8, bits, mixed);
            }
            reference(n, a.data(), ld, ref.data(), stride, transposed, unit);
            Rtrsv("L", transposed ? "T" : "N", unit ? "U" : "N", n, a.data(), ld, x.data(), stride);
            for (size_t i = 0; i < x.size(); ++i) if (!exact(x[i].get_mpf_t(), ref[i].get_mpf_t())) {
                std::fprintf(stderr, "Mismatch: bits=%d n=%d mixed=%d transposed=%d unit=%d stride=%d index=%zu\n",
                             bits, n, mixed, transposed, unit, stride, i);
                return 1;
            }
            ++cases;
            elements += x.size();
        }
    }
    std::printf("%d cases; %d bit-identical values including guards\n", cases, elements);
}
