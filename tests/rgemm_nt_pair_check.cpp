/* Distributed under the GNU General Public License, version 3 or later; see LICENSE.
   NEW FILE (GPLv3 or later), 2026-12-12: compare NT column updates with
   scalar GMP operations, including all live limbs and output padding. */
#include <mpblas_gmp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

void Rgemm_NT_omp(mplapackint, mplapackint, mplapackint, mpf_class,
                  mpf_class *, mplapackint, mpf_class *, mplapackint,
                  mpf_class, mpf_class *, mplapackint);

static bool same(mpf_srcptr a, mpf_srcptr b) {
    return a->_mp_prec == b->_mp_prec && a->_mp_size == b->_mp_size &&
           a->_mp_exp == b->_mp_exp &&
           !std::memcmp(a->_mp_d, b->_mp_d, std::abs(a->_mp_size) * sizeof(mp_limb_t));
}

static bool check(int m, int n, int k, int mode, int bits) {
    mpf_set_default_prec(bits);
    const int lda = m + 2, ldb = n + 3, ldc = m + 4;
    std::vector<mpf_class> a(lda*k), b(ldb*k), got(ldc*n), want(ldc*n);
    gmp_randclass rng(gmp_randinit_mt);
    rng.seed(29);
    for (auto &x : a) x = rng.get_f(bits);
    for (int z = 0; z < k; ++z)
        for (int j = 0; j < n; ++j) {
            if (mode == 0 || (mode == 2 && (j + z) % 3 == 0)) continue;
            auto &x = b[j + z*ldb];
            x = rng.get_f(bits);
            if ((z+j) % 2) x = -x;
        }
    for (size_t i = 0; i < got.size(); ++i) {
        got[i] = rng.get_f(bits);
        want[i] = got[i];
    }
    mpf_class alpha = -0.8125, beta = mode == 0 ? 1.0 : mode == 1 ? 0.0 : -0.6875;
    Rgemm_NT_omp(m,n,k,alpha,a.data(),lda,b.data(),ldb,beta,got.data(),ldc);
    mpf_class scale, product;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            auto &x = want[i + j*ldc];
            if (beta == 0) x = 0;
            else if (beta != 1) x *= beta;
        }
        for (int z = 0; z < k; ++z) {
            if (b[j + z*ldb] == 0) continue;
            mpf_set(scale.get_mpf_t(), alpha.get_mpf_t());
            mpf_mul(scale.get_mpf_t(), scale.get_mpf_t(), b[j + z*ldb].get_mpf_t());
            for (int i = 0; i < m; ++i) {
                auto x = want[i + j*ldc].get_mpf_t();
                mpf_mul(product.get_mpf_t(), scale.get_mpf_t(), a[i + z*lda].get_mpf_t());
                mpf_add(x, x, product.get_mpf_t());
            }
        }
    }
    for (size_t i = 0; i < got.size(); ++i)
        if (!same(want[i].get_mpf_t(), got[i].get_mpf_t())) {
            std::fprintf(stderr,"NT mismatch: m=%d n=%d k=%d mode=%d bits=%d index=%zu\n",
                         m,n,k,mode,bits,i);
            return false;
        }
    return true;
}

int main() {
    for (int threads : {1, 4}) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
        for (int bits : {200, 512, 1536})
            for (int mode : {0, 1, 2})
                for (int n : {3, 4, 17, 18})
                    if (!check(65,n,33,mode,bits)) return 1;
    }
    std::puts("NT column updates match scalar GMP");
}
