/*
 * The rows of the Gauss–Hermite LSF ⊗ box band operator (hermite_fill).
 *
 * Compiled at run time by torchsky._native_kernels with the system C
 * compiler and called through ctypes; the torch code of
 * torchsky.spectral_hermite (hermite_repeated_integrals and the rows of
 * hermite_operator) is the reference and the fallback.
 *
 * Pixel p's LSF is (1 − A) φ_σ(t)[1 + Σ h_n He_n(t/σ)] + A φ_{rσ}(t) and its
 * kernel K_p(u) = [G(u − a) − G(u − b)]/(b − a) over its box. B_j is a sum of
 * truncated powers at its knots with jumps J_jim, so
 * W_pj = Σ_{i,m} J_jim R_{m+1}(t_{j+i} + ζ), R_q the divided difference over
 * the box of Φ_q, the q-fold integral of 1 − G from the right (F_q) or
 * (−1)^{q+1} that of G from the left (L_q), whichever side B_j lies on. A
 * row evaluates Φ_q at its knots once and sums the jumps of each of its
 * columns; the response derivatives in (ζ, stretch, ln σ) are combinations
 * of R_{q−2}, R_{q−1}, R_q, their width derivatives P_q, P2_q and τ − c.
 *
 * Every step runs over a row's knots or columns in a loop the compiler
 * vectorises, the exponential and the normal tail included (exponential,
 * tails), and on x86-64 the loader picks the build for the CPU's vectors.
 *
 * Arrays are contiguous float64 and int64. jumps is [n_basis, p + 2, p + 1];
 * hermite is [n_rows, n_h]; wing is [n_rows, 2] (A, r). mode 0 fills the
 * values, 1 adds ∂W/∂ζ, 2 adds the nine response derivatives. values is
 * the band [n_out, n_rows, w]: row i's first width[i] entries are the
 * columns first[i] .. first[i] + width[i] − 1, the rest zero.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__)
#define VECTOR_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define VECTOR_CLONES
#endif
/* Compiled into each clone with its vectors. */
#define INLINE static inline __attribute__((always_inline))

#define P_MAX 7
#define H_MAX 16
/* Φ_q for q = −1 .. p + 1. */
#define Q_MAX (P_MAX + 3)
#define N_OUT 10
/* The sequences of a side: R, P and P2, each at most Q_MAX long. */
#define SEQ_MAX (3 * Q_MAX)

static const double INV_SQRT_2PI = 0.39894228040143267794;

/* exp(x) for −708 <= x <= 0: 2^k e^r with |r| <= ln2/2, e^r by its Taylor
 * series, whose first term left out is 4e-18. */
INLINE double exponential(double x) {
    const double shift = 6755399441055744.0; /* 1.5 · 2^52 rounds to integer */
    double n = x * 1.4426950408889634074 + shift;
    uint64_t bits;
    memcpy(&bits, &n, sizeof bits);
    n -= shift;
    double r = (x - n * 6.93147180369123816490e-01) - n * 1.90821492927058770002e-10;
    double e = 1.0 / 6227020800.0;
    e = e * r + 1.0 / 479001600.0;
    e = e * r + 1.0 / 39916800.0;
    e = e * r + 1.0 / 3628800.0;
    e = e * r + 1.0 / 362880.0;
    e = e * r + 1.0 / 40320.0;
    e = e * r + 1.0 / 5040.0;
    e = e * r + 1.0 / 720.0;
    e = e * r + 1.0 / 120.0;
    e = e * r + 1.0 / 24.0;
    e = e * r + 1.0 / 6.0;
    e = e * r + 0.5;
    e = e * r + 1.0;
    e = e * r + 1.0;
    bits = (bits + 1023) << 52;
    double scale;
    memcpy(&scale, &bits, sizeof scale);
    return e * scale;
}

/* Mills' ratio Φ(−a)/φ(a) for a >= 0, to 4e-16: (1 + a) times it is a
 * polynomial in (a − 5)/(a + 5), its Chebyshev series on a >= 0. */
INLINE double mills(double a) {
    double y = (a - 5.0) / (a + 5.0);
    double v = 6.28837849276316623e-11;
    v = v * y - 9.56483290919118185e-10;
    v = v * y - 1.08469256623361897e-09;
    v = v * y + 1.10320711371252145e-08;
    v = v * y + 1.00828957417408273e-08;
    v = v * y - 7.75852023324202716e-08;
    v = v * y - 6.73832347915602471e-08;
    v = v * y + 4.91996233098460915e-07;
    v = v * y + 3.21971316219778712e-07;
    v = v * y - 3.27728763316584977e-06;
    v = v * y - 1.77234381934797621e-07;
    v = v * y + 2.27096127092133511e-05;
    v = v * y - 2.48054584471826149e-05;
    v = v * y - 1.34374278557104532e-04;
    v = v * y + 4.57043818200071085e-04;
    v = v * y + 1.95306383707886689e-05;
    v = v * y - 4.20129031066357288e-03;
    v = v * y + 1.63482312810293816e-02;
    v = v * y - 3.80265921877623661e-02;
    v = v * y + 6.15050458401864980e-02;
    v = v * y - 6.61776007789934007e-02;
    v = v * y + 2.50721793016388007e-02;
    v = v * y + 7.77815988687355353e-02;
    v = v * y - 2.29487538252113155e-01;
    v = v * y + 1.15684862829189461e+00;
    return v / (1.0 + a);
}

/* plus[k + 1] = j_k(y) and minus[k + 1] = j_k(−y), k = −1 .. order, at the n
 * points y, planes stride apart: j_{−1} = φ, j_0(y) = Φ(−y),
 * k j_k = j_{k−2} − y j_{k−1}. Beyond 26 widths φ is held at its value there
 * (1e-147), far from the subnormal numbers, on which a CPU is slow. */
INLINE void tails(const double *restrict y, int n, int stride, int order,
                  double *restrict minus, double *restrict plus) {
    for (int i = 0; i < n; ++i) {
        double a = fabs(y[i]);
        a = a < 26.0 ? a : 26.0;
        double phi = exponential(-0.5 * a * a) * INV_SQRT_2PI;
        plus[i] = minus[i] = phi;
        minus[stride + i] = phi * mills(a);
    }
    for (int i = 0; i < n; ++i) {
        double far = minus[stride + i], near = 1.0 - far, up = y[i];
        plus[stride + i] = up > 0.0 ? far : near;
        minus[stride + i] = up > 0.0 ? near : far;
    }
    for (int k = 1; k <= order; ++k) {
        double *restrict p = plus + (size_t)k * stride;
        double *restrict m = minus + (size_t)k * stride;
        double part = 1.0 / k;
        for (int i = 0; i < n; ++i) {
            p[stride + i] = (p[i - stride] - y[i] * p[i]) * part;
            m[stride + i] = (m[i - stride] + y[i] * m[i]) * part;
        }
    }
}

/* Φ_q of G at the points t for q = lowest .. order, in planes q − lowest: F_q
 * in right and (−1)^{q+1} L_q in left. work holds 4 (Q_MAX + 1) + H_MAX + 4
 * planes. */
INLINE void profile(const double *restrict t, int n, int stride, double s,
                    const double *h, int n_h, double amp, double ratio, int order,
                    int lowest, double *restrict left, double *restrict right,
                    double *restrict work) {
    size_t block = (size_t)(Q_MAX + 1) * stride;
    double *fl = work, *fr = work + block, *wl = fr + block, *wr = wl + block;
    double *y = wr + block, *wide_y = y + stride, *he = wide_y + stride;
    double inverse = 1.0 / s, wide_inverse = 1.0 / (ratio * s);
    for (int i = 0; i < n; ++i) {
        y[i] = t[i] * inverse;
        wide_y[i] = t[i] * wide_inverse;
    }
    int n_he = n_h - lowest; /* He_0 .. He_{n_h − 1 − lowest} */
    for (int i = 0; i < n; ++i) he[i] = 1.0;
    if (n_he > 1)
        for (int i = 0; i < n; ++i) he[stride + i] = y[i];
    for (int m = 1; m + 1 < n_he; ++m) {
        double *restrict o = he + (size_t)(m + 1) * stride;
        for (int i = 0; i < n; ++i)
            o[i] = y[i] * o[i - stride] - m * o[i - 2 * stride];
    }
    tails(y, n, stride, order, fl, fr);
    if (amp != 0.0) tails(wide_y, n, stride, order, wl, wr);
    const double *phi = fr;
    for (int q = lowest; q <= order; ++q) {
        double *restrict l = left + (size_t)(q - lowest) * stride;
        double *restrict r = right + (size_t)(q - lowest) * stride;
        double flip = ((q + 1) & 1) ? -1.0 : 1.0;
        const double *cl = fl + (size_t)(q + 1) * stride;
        const double *cr = fr + (size_t)(q + 1) * stride;
        for (int i = 0; i < n; ++i) {
            l[i] = cl[i];
            r[i] = cr[i];
        }
        for (int m = 1; m <= n_h; ++m) {
            double hm = h[m - 1];
            if (m <= q) {
                const double *a = fl + (size_t)(q - m + 1) * stride;
                const double *b = fr + (size_t)(q - m + 1) * stride;
                double odd = (m & 1) ? -hm : hm;
                for (int i = 0; i < n; ++i) {
                    l[i] += odd * a[i];
                    r[i] += hm * b[i];
                }
            } else {
                const double *e = he + (size_t)(m - q - 1) * stride;
                for (int i = 0; i < n; ++i) {
                    double term = hm * e[i] * phi[i];
                    l[i] += flip * term;
                    r[i] += term;
                }
            }
        }
        double core = (1.0 - amp) * pow(s, q);
        for (int i = 0; i < n; ++i) {
            l[i] *= flip * core;
            r[i] *= core;
        }
        if (amp != 0.0) {
            double wide = amp * pow(ratio * s, q);
            const double *a = wl + (size_t)(q + 1) * stride;
            const double *b = wr + (size_t)(q + 1) * stride;
            for (int i = 0; i < n; ++i) {
                l[i] += flip * wide * a[i];
                r[i] += wide * b[i];
            }
        }
    }
}

/* One side's sequences at the knots from Φ at the box's edges, a plane each:
 * R_k (k = lowest .. order), then for the response P_k (k > lowest) and P2_k
 * (k > lowest + 1). */
INLINE void sequences(const double *restrict pa, const double *restrict pb,
                      const double *restrict ta, const double *restrict tb, int n,
                      int stride, double size, int order, int lowest, int response,
                      double *restrict out) {
    double inverse = 1.0 / size;
    for (int k = lowest; k <= order; ++k, out += stride) {
        const double *a = pa + (size_t)(k - lowest) * stride;
        const double *b = pb + (size_t)(k - lowest) * stride;
        for (int i = 0; i < n; ++i) out[i] = (b[i] - a[i]) * inverse;
    }
    if (!response) return;
    for (int k = lowest + 1; k <= order; ++k, out += stride) {
        const double *a = pa + (size_t)(k - lowest) * stride;
        const double *b = pb + (size_t)(k - lowest) * stride;
        for (int i = 0; i < n; ++i) {
            double db = k * b[i] + tb[i] * b[i - stride];
            double da = k * a[i] + ta[i] * a[i - stride];
            out[i] = (db - da) * inverse;
        }
    }
    for (int k = lowest + 2; k <= order; ++k, out += stride) {
        const double *a = pa + (size_t)(k - lowest) * stride;
        const double *b = pb + (size_t)(k - lowest) * stride;
        double k2 = k * k, k1 = 2 * k - 1;
        for (int i = 0; i < n; ++i) {
            double db = k2 * b[i]
                + tb[i] * (k1 * b[i - stride] + tb[i] * b[i - 2 * stride]);
            double da = k2 * a[i]
                + ta[i] * (k1 * a[i - stride] + ta[i] * a[i - 2 * stride]);
            out[i] = (db - da) * inverse;
        }
    }
}

/* What a jump of the q − 1st derivative at each knot adds to each output, a
 * plane each; offset is τ − c. */
INLINE void contributions(const double *restrict seq, const double *restrict offset,
                          int n, int stride, int q, int order, int lowest, int mode,
                          double *restrict out) {
    int n_r = order + 1 - lowest;
    const double *r0 = seq + (size_t)(q - lowest) * stride;
    const double *r1 = r0 - stride;
    double *o[N_OUT];
    for (int k = 0; k < N_OUT; ++k) o[k] = out + (size_t)k * stride;
    for (int i = 0; i < n; ++i) o[0][i] = r0[i];
    if (mode == 0) return;
    for (int i = 0; i < n; ++i) o[1][i] = -r1[i];
    if (mode == 1) return;
    const double *r2 = r1 - stride;
    /* P_k is plane n_r + k − (lowest + 1), P2_k plane 2 n_r − 1 + k − (lowest + 2). */
    const double *p0 = seq + (size_t)(n_r + q - lowest - 1) * stride;
    const double *p1 = p0 - stride;
    const double *p2 = seq + (size_t)(2 * n_r - 1 + q - lowest - 2) * stride;
    double c1 = q - 1, c2 = q - 2;
    for (int i = 0; i < n; ++i) {
        double x = offset[i];
        o[2][i] = c1 * r0[i] + x * r1[i];
        o[3][i] = p0[i];
        o[4][i] = r2[i];
        o[5][i] = -c2 * r1[i] - x * r2[i];
    }
    for (int i = 0; i < n; ++i) {
        double x = offset[i];
        o[6][i] = -p1[i];
        o[7][i] = c1 * c2 * r0[i] + x * (2.0 * c2 * r1[i] + x * r2[i]);
        o[8][i] = c1 * p0[i] + x * p1[i];
        o[9][i] = p2[i];
    }
}

/* Fill rows r0 .. r1 − 1 of the band values [n_out, n_rows, w]. Returns 0, or
 * 1 without the working memory. */
VECTOR_CLONES
int hermite_fill(int64_t r0, int64_t r1, int64_t n_rows, const double *a,
                 const double *b, const double *sigma, const double *hermite,
                 int64_t n_h, const double *wing, const double *zeta,
                 const int64_t *first, const int64_t *width, const double *knots,
                 const double *jumps, int64_t degree, int64_t mode, int64_t w,
                 double *values) {
    int d = (int)degree, order = d + 1, response = mode == 2;
    int lowest = response ? -1 : 0;
    int n_out = mode == 2 ? N_OUT : (mode == 1 ? 2 : 1);
    int stride = ((int)w + d + 1 + 7) / 8 * 8;
    /* The columns r0 .. r1 − 1 reach, and for each order m of derivative how
     * many of those before a column have a jump of it: a smooth spline's
     * interior columns have the highest alone. */
    int64_t lo = INT64_MAX, hi = 0;
    for (int64_t r = r0; r < r1; ++r) {
        if (width[r] <= 0) continue;
        if (first[r] < lo) lo = first[r];
        if (first[r] + width[r] > hi) hi = first[r] + width[r];
    }
    int64_t n_col = hi > lo ? hi - lo : 0;
    size_t planes = 4 * (Q_MAX + 1) + (H_MAX + 4) + 4 * Q_MAX + 2 * SEQ_MAX + 3
                    + 2 * N_OUT + (P_MAX + 2);
    double *memory = malloc(sizeof(double) * planes * (size_t)stride);
    int32_t *jumping = malloc(sizeof(int32_t) * (size_t)(d + 1) * (size_t)(n_col + 1));
    if (!memory || !jumping) {
        free(memory);
        free(jumping);
        return 1;
    }
    for (int m = 0; m <= d; ++m) jumping[m] = 0;
    for (int64_t j = 0; j < n_col; ++j)
        for (int m = 0; m <= d; ++m) {
            int any = 0;
            for (int i = 0; i <= d + 1; ++i)
                any |= jumps[((size_t)(lo + j) * (d + 2) + i) * (d + 1) + m] != 0.0;
            jumping[(j + 1) * (d + 1) + m] = jumping[j * (d + 1) + m] + any;
        }
    double *work = memory;
    double *la = work + (size_t)(4 * (Q_MAX + 1) + H_MAX + 4) * stride;
    double *ra = la + (size_t)Q_MAX * stride, *lb = ra + (size_t)Q_MAX * stride;
    double *rb = lb + (size_t)Q_MAX * stride;
    double *seq_r = rb + (size_t)Q_MAX * stride;
    double *seq_l = seq_r + (size_t)SEQ_MAX * stride;
    double *ta = seq_l + (size_t)SEQ_MAX * stride, *tb = ta + stride;
    double *offset = tb + stride;
    double *out_r = offset + stride, *out_l = out_r + (size_t)N_OUT * stride;
    double *jump = out_l + (size_t)N_OUT * stride;
    for (int64_t r = r0; r < r1; ++r) {
        for (int o = 0; o < n_out; ++o)
            memset(values + ((int64_t)o * n_rows + r) * w, 0, sizeof(double) * w);
        int cols = (int)width[r];
        if (cols <= 0) continue;
        double ar = a[r], br = b[r], z = zeta[r];
        double amp = wing[2 * r];
        double ratio = amp > 0.0 ? wing[2 * r + 1] : 1.0;
        const double *h = hermite + r * n_h;
        double size = br - ar, middle = 0.5 * (ar + br);
        int64_t j0 = first[r];
        int n_knot = cols + d + 1;
        for (int k = 0; k < n_knot; ++k) {
            double t = knots[j0 + k] + z;
            ta[k] = t - ar;
            tb[k] = t - br;
            offset[k] = t - middle;
        }
        profile(ta, n_knot, stride, sigma[r], h, (int)n_h, amp, ratio, order, lowest,
                la, ra, work);
        profile(tb, n_knot, stride, sigma[r], h, (int)n_h, amp, ratio, order, lowest,
                lb, rb, work);
        /* The columns centred beyond the pixel's middle, from right on, take
         * the integrals from the right; the others those from the left. */
        int right = 0;
        while (right < cols
               && 0.5 * (knots[j0 + right] + knots[j0 + right + d + 1]) + z <= middle)
            ++right;
        if (right < cols)
            sequences(ra, rb, ta, tb, n_knot, stride, size, order, lowest, response,
                      seq_r);
        if (right > 0)
            sequences(la, lb, ta, tb, n_knot, stride, size, order, lowest, response,
                      seq_l);
        const int32_t *before = jumping + (j0 - lo) * (d + 1);
        const int32_t *after = before + (size_t)cols * (d + 1);
        for (int m = 0; m <= d; ++m) {
            if (after[m] == before[m]) continue;
            for (int i = 0; i <= d + 1; ++i) {
                const double *from = jumps + ((size_t)j0 * (d + 2) + i) * (d + 1) + m;
                size_t next = (size_t)(d + 2) * (d + 1);
                for (int c = 0; c < cols; ++c)
                    jump[(size_t)i * stride + c] = from[c * next];
            }
            if (right < cols)
                contributions(seq_r, offset, n_knot, stride, m + 1, order, lowest,
                              (int)mode, out_r);
            if (right > 0)
                contributions(seq_l, offset, n_knot, stride, m + 1, order, lowest,
                              (int)mode, out_l);
            for (int o = 0; o < n_out; ++o) {
                double *restrict v = values + ((int64_t)o * n_rows + r) * w;
                for (int i = 0; i <= d + 1; ++i) {
                    const double *restrict jv = jump + (size_t)i * stride;
                    const double *restrict vl = out_l + (size_t)o * stride + i;
                    const double *restrict vr = out_r + (size_t)o * stride + i;
                    for (int c = 0; c < right; ++c) v[c] += jv[c] * vl[c];
                    for (int c = right; c < cols; ++c) v[c] += jv[c] * vr[c];
                }
            }
        }
    }
    free(memory);
    free(jumping);
    return 0;
}
