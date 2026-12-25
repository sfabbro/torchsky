/*
 * The band operator of torchsky.spectral_operator: its rows (band_geometry,
 * band_fill) and its apply (band_apply).
 *
 * Compiled at run time by torchsky._native_kernels with the system C
 * compiler and called through ctypes; the torch functions it mirrors
 * (_operator_rows, _moments_by_parts, _moments_by_quadrature, _entry_terms,
 * _contract_terms, _band_gather) are the reference and the fallback. A row's
 * support [a - nσ, b + nσ], clipped to the domain, is cut at its clipped
 * edges and at every breakpoint; each piece's kernel moments, entry terms and
 * power-basis contraction are accumulated into the row's band in piece
 * order, so nothing per piece is stored.
 *
 * Arrays are contiguous: float64 coordinates, int64 indices, keep as one byte
 * a row. power_basis is [p + 1 (power m), p + 1 (entry), n_power], the
 * span power basis at breakpoints power_offset .. power_offset + n_power - 1.
 * values is the band [n_out, n_rows, w]: row i's first width[i] entries are
 * the columns start[i] .. start[i] + width[i] - 1, the rest zero.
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

#define P_MAX 7
#define N_OUT 10

static const double SQRT1_2 = 0.70710678118654752440;
static const double INV_SQRT_2PI = 0.39894228040143267794;

/* Φ(x), as torch.special.ndtr. */
static double ndtr(double x) {
    double y = x * SQRT1_2;
    double z = fabs(y);
    if (z < SQRT1_2) return 0.5 + 0.5 * erf(y);
    double r = 0.5 * erfc(z);
    return y > 0.0 ? 1.0 - r : r;
}

/* out[k] = j_k(y), k = 0..order: repeated integrals of the normal tail,
 * j_0 = Φ(−y). */
static void tail_integrals(double y, int order, double y_max, double *out) {
    if (y > y_max) y = y_max;
    double prev2 = exp(-0.5 * y * y) * INV_SQRT_2PI;
    double prev1 = ndtr(-y);
    out[0] = prev1;
    for (int k = 1; k <= order; ++k) {
        double next = (prev2 - y * prev1) * (1.0 / k);
        prev2 = prev1;
        prev1 = next;
        out[k] = next;
    }
}

/* First index whose breakpoint is > x (right) or >= x (left). */
static int64_t upper_bound(const double *v, int64_t n, double x) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (v[mid] <= x) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static int64_t lower_bound(const double *v, int64_t n, double x) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (v[mid] < x) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static double clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static int64_t clamp_index(int64_t i, int64_t hi) {
    return i < 0 ? 0 : (i > hi ? hi : i);
}

/* A row's clipped support and its breakpoints strictly inside it. */
typedef struct {
    double lo, a, b, hi;  /* clipped [a − nσ, a, b, b + nσ] */
    int64_t first, count; /* breaks[first .. first + count − 1] in (lo, hi) */
    int keep;
} Row;

static Row row_setup(double a, double b, double s, uint8_t keep, double n_sigma,
                     const double *breaks, int64_t n_breaks) {
    Row r;
    double d_lo = breaks[0], d_hi = breaks[n_breaks - 1];
    double reach = n_sigma * s;
    r.lo = clamp(a - reach, d_lo, d_hi);
    r.hi = clamp(b + reach, d_lo, d_hi);
    r.a = clamp(a, d_lo, d_hi);
    r.b = clamp(b, d_lo, d_hi);
    r.keep = keep && r.hi > r.lo;
    r.first = upper_bound(breaks, n_breaks, r.lo);
    int64_t stop = lower_bound(breaks, n_breaks, r.hi);
    r.count = r.keep && stop > r.first ? stop - r.first : 0;
    return r;
}

/* Each row's first column and column count (0 and 0 without pieces). */
void band_geometry(int64_t r0, int64_t r1, const double *a, const double *b,
                   const double *sigma, const uint8_t *keep, double n_sigma,
                   const double *breaks, int64_t n_breaks,
                   const int64_t *break_span, int64_t p, int64_t *start,
                   int64_t *width) {
    for (int64_t i = r0; i < r1; ++i) {
        Row r = row_setup(a[i], b[i], sigma[i], keep[i], n_sigma, breaks, n_breaks);
        if (!r.keep) {
            start[i] = 0;
            width[i] = 0;
            continue;
        }
        int64_t s0 = break_span[clamp_index(r.first - 1, n_breaks - 1)];
        int64_t s1 = break_span[clamp_index(r.first - 1 + r.count, n_breaks - 1)];
        start[i] = s0 - p;
        width[i] = s1 - s0 + p + 1;
    }
}

/* j_0 .. j_order of both edges at a bound v: y_e = |e − v|/σ, the distance
 * on the piece's side of e, so neighbouring pieces share it. */
static void bound_tails(double v, double ea, double eb, double safe, int order,
                        double y_max, double t[2][P_MAX + 3]) {
    tail_integrals(fabs(ea - v) / safe, order, y_max, t[0]);
    tail_integrals(fabs(eb - v) / safe, order, y_max, t[1]);
}

/* μ_m = ∫_{v0}^{v1} ΔK(v) x^m dv by parts (spans with h >= σ/4), from the
 * tails at the piece's ends. */
static void moments_by_parts(double x0, double x1, double h, double v0,
                             double ea, double eb, double s, int p,
                             double t0[2][P_MAX + 3], double t1[2][P_MAX + 3],
                             double *mu) {
    double ratio = s / h;
    double xs[2] = {x0, x1}, edges[2] = {ea, eb};
    double coef[P_MAX + 1][2];
    memset(coef, 0, sizeof coef);
    for (int e = 0; e < 2; ++e) {
        double side = v0 < edges[e] ? 1.0 : -1.0;
        double step = -side * ratio;
        double factor = (e == 0 ? 1.0 : -1.0) * s;
        for (int k = 0; k <= p; ++k) {
            coef[k][0] += factor * t0[e][k + 1];
            coef[k][1] += factor * t1[e][k + 1];
            factor *= step;
        }
    }
    double powers[2][P_MAX + 2];
    for (int end = 0; end < 2; ++end) {
        powers[end][0] = 1.0;
        for (int m = 1; m <= p + 1; ++m) powers[end][m] = powers[end][m - 1] * xs[end];
    }
    double inside = (v0 >= ea && v0 < eb) ? h : 0.0;
    for (int m = 0; m <= p; ++m) {
        double term[2] = {0.0, 0.0};
        double fall = 1.0;
        for (int k = 0; k <= m; ++k) {
            for (int end = 0; end < 2; ++end)
                term[end] += fall * coef[k][end] * powers[end][m - k];
            fall *= (double)(m - k);
        }
        double box = inside * (powers[1][m + 1] - powers[0][m + 1]) / (m + 1);
        mu[m] = term[1] - term[0] + box;
    }
}

/* The Gauss–Legendre twin for spans with h < σ/4. */
static void moments_by_quadrature(double x0, double x1, double v0, double v1,
                                  double ea, double eb, double s, int p,
                                  const double *gt, const double *gw, int n_gauss,
                                  double *mu) {
    for (int m = 0; m <= p; ++m) mu[m] = 0.0;
    double centre = 0.5 * (ea + eb);
    for (int j = 0; j < n_gauss; ++j) {
        double node = v0 + gt[j] * (v1 - v0);
        double mirror = node < centre ? 1.0 : -1.0;
        double kernel = mirror * (ndtr(mirror * (node - ea) / s) -
                                  ndtr(mirror * (node - eb) / s));
        double weighted = gw[j] * (v1 - v0) * kernel;
        double x = x0 + gt[j] * (x1 - x0);
        double xm = 1.0;
        for (int m = 0; m <= p; ++m) {
            mu[m] += weighted * xm;
            xm *= x;
        }
    }
}

/* ΔK at v, mirrored past the pixel's centre. */
static double kernel_at(double v, double ea, double eb, double safe) {
    double side = v < 0.5 * (ea + eb) ? 1.0 : -1.0;
    return side * (ndtr(side * (v - ea) / safe) - ndtr(side * (v - eb) / safe));
}

/* kernel_at from the edges' j_0 = Φ(−|e − v|/σ) at v (bound_tails), as
 * Φ(x) = j_0 for x <= 0 and 1 − j_0 above. */
static double kernel_from_tails(double v, double ea, double eb,
                                const double t[2][P_MAX + 3]) {
    double side = v < 0.5 * (ea + eb) ? 1.0 : -1.0;
    double fa = side * (v - ea) <= 0.0 ? t[0][0] : 1.0 - t[0][0];
    double fb = side * (v - eb) <= 0.0 ? t[1][0] : 1.0 - t[1][0];
    return side * (fa - fb);
}

/*
 * g[o][m]: output o's entries on a piece are Σ_m g[o][m] C[m][·]. Output 0 is
 * the weight; n_out = 2 adds ∂/∂ζ; n_out = 10 the response derivatives.
 */
static void entry_terms(const double *mu, double h, double xc, double s, double ends,
                        int has_ends, int p, int n_out, double g[N_OUT][P_MAX + 1]) {
    memset(g, 0, sizeof(double) * N_OUT * (P_MAX + 1));
    for (int m = 0; m <= p; ++m) g[0][m] = mu[m];
    if (n_out == 1) return;
    int response = n_out > 2;
    double inv_h = 1.0 / h;
    double inv_h2 = inv_h * inv_h;
    double s2 = s * s;
    for (int m = 1; m <= p; ++m) {
        g[1][m] = -(m * inv_h) * mu[m - 1];
        if (!response) continue;
        g[2][m] = m * (mu[m] - xc * mu[m - 1]);
        if (m < 2) continue;
        double c2 = (double)(m * (m - 1));
        double f2 = c2 * inv_h2 * mu[m - 2];
        g[3][m] = s2 * f2;
        g[4][m] = f2;
        g[5][m] = -(c2 * inv_h) * (mu[m - 1] - xc * mu[m - 2]);
        g[7][m] = c2 * (mu[m] - 2.0 * xc * mu[m - 1] + xc * xc * mu[m - 2]);
        double c3 = c2 * (m - 2);
        int has_g3 = 0, has_f4 = 0;
        double g3 = 0.0, f4 = 0.0;
        if (m >= 3) {
            g[6][m] = -s2 * (c3 * inv_h2 * inv_h) * mu[m - 3];
            g3 = c3 * inv_h2 * (mu[m - 2] - xc * mu[m - 3]);
            has_g3 = 1;
        }
        if (m >= 4) {
            f4 = (c2 * (m - 2) * (m - 3)) * inv_h2 * inv_h2 * mu[m - 4];
            has_f4 = 1;
        } else if (has_ends && m == p) {
            f4 = c3 * inv_h2 * inv_h * ends;
            has_f4 = 1;
        }
        g[8][m] = s2 * (has_g3 ? 2.0 * f2 + g3 : 2.0 * f2);
        g[9][m] = s2 * (has_f4 ? 2.0 * f2 + s2 * f4 : 2.0 * f2);
    }
}

/* Fill rows r0 .. r1 − 1 of the band values [n_out, n_rows, w]. */
void band_fill(int64_t r0, int64_t r1, int64_t n_rows, const double *a,
               const double *b, const double *sigma, const uint8_t *keep,
               double n_sigma, const double *knots, const double *breaks,
               int64_t n_breaks, const int64_t *break_span,
               const double *power_basis, int64_t power_offset, int64_t n_power,
               int64_t p, const double *gauss_t, const double *gauss_w,
               int64_t n_gauss, double by_parts_sigma, double tail_y_max,
               int64_t n_out, const int64_t *start, int64_t w, double *values) {
    int pp = (int)p;
    int no = (int)n_out;
    int has_ends = no > 2 && pp == 3;
    double j_n[2];
    tail_integrals(n_sigma, 1, tail_y_max, j_n);
    int64_t stride = (p + 1) * n_power;
    int64_t plane = n_rows * w;
    for (int64_t i = r0; i < r1; ++i) {
        for (int o = 0; o < no; ++o) memset(values + o * plane + i * w, 0, sizeof(double) * w);
        Row r = row_setup(a[i], b[i], sigma[i], keep[i], n_sigma, breaks, n_breaks);
        if (!r.keep) continue;
        double ea = a[i], eb = b[i], s = sigma[i];
        double safe = s > 0.0 ? s : 1.0;
        /* Mass of the truncated kernel: Δ − 2σ (j_1(n) − j_1(n + Δ/σ)). */
        double delta = eb - ea, j_far[2];
        tail_integrals(n_sigma + delta / safe, 1, tail_y_max, j_far);
        double mass = delta - 2.0 * s * (j_n[1] - j_far[1]);
        /* The tails and ΔK at the piece's start, carried from the previous
         * piece's end when it computed them. */
        double tails[2][2][P_MAX + 3];
        int cur = 0, have_tails = 0;
        double k_start = has_ends ? kernel_at(r.lo, ea, eb, safe) : 0.0;
        /* Merge [lo, a, b, hi] with the breakpoints; an edge goes before an
         * equal breakpoint. */
        double extras[4] = {r.lo, r.a, r.b, r.hi};
        int ie = 1;
        int64_t ik = 0, seen = 0;
        double v0 = r.lo;
        while (ie < 4 || ik < r.count) {
            double v1;
            int is_knot;
            if (ie < 4 && (ik >= r.count || extras[ie] <= breaks[r.first + ik])) {
                v1 = extras[ie++];
                is_knot = 0;
            } else {
                v1 = breaks[r.first + ik++];
                is_knot = 1;
            }
            /* Piece [v0, v1]: its span is fixed by the knots at or left of v0. */
            int64_t brk = clamp_index(r.first - 1 + seen, n_breaks - 1);
            int64_t span = break_span[brk];
            double t0 = knots[span];
            double h = knots[span + 1] - t0;
            double x0 = (v0 - t0) / h, x1 = (v1 - t0) / h;
            double mu[P_MAX + 1];
            double k_end = 0.0;
            if (h < by_parts_sigma * s) {
                moments_by_quadrature(x0, x1, v0, v1, ea, eb, s, pp, gauss_t, gauss_w,
                                      (int)n_gauss, mu);
                have_tails = 0;
                if (has_ends) k_end = kernel_at(v1, ea, eb, safe);
            } else {
                if (!have_tails)
                    bound_tails(v0, ea, eb, safe, pp + 1, tail_y_max, tails[cur]);
                bound_tails(v1, ea, eb, safe, pp + 1, tail_y_max, tails[1 - cur]);
                moments_by_parts(x0, x1, h, v0, ea, eb, s, pp, tails[cur], tails[1 - cur],
                                 mu);
                if (has_ends) k_end = kernel_from_tails(v1, ea, eb, tails[1 - cur]);
                cur = 1 - cur;
                have_tails = 1;
            }
            for (int m = 0; m <= pp; ++m) mu[m] /= mass;
            double ends = 0.0;
            if (has_ends) {
                ends = (k_start - k_end) / mass;
                k_start = k_end;
            }
            double g[N_OUT][P_MAX + 1];
            entry_terms(mu, h, (0.5 * (ea + eb) - t0) / h, s, ends, has_ends, pp, no, g);
            const double *basis = power_basis + (brk - power_offset);
            int64_t column = i * w + span - p - start[i];
            for (int o = 0; o < no; ++o) {
                double *dst = values + o * plane + column;
                for (int e = 0; e <= pp; ++e) {
                    double acc = 0.0;
                    for (int m = 0; m <= pp; ++m)
                        acc += g[o][m] * basis[m * stride + e * n_power];
                    dst[e] += acc;
                }
            }
            if (is_knot) ++seen;
            v0 = v1;
        }
    }
}

#define M_BLOCK 8
#define N_BLOCK 4
/* One slot's coefficients of M_BLOCK copies. */
typedef double Block __attribute__((vector_size(8 * M_BLOCK), aligned(8), may_alias));

/*
 * out = W c on rows r0 .. r1 − 1 of a band [n_rows, w] whose rows belong to
 * groups of n_pix. The coefficients of copy m and group g start at
 * coeffs + m · stride_m + g · stride_g (a stride of 0 shares them), and out
 * is [n_m, n_rows]. Each output sums values[r, j] · c[start[r] + j] over the
 * row's w slots in order, skipping the slots past n_c (zero coefficients).
 * The copies run in blocks of eight, a block's coefficients interleaved in a
 * buffer over the columns the group's rows reach, so a slot is one vector
 * step, and four blocks at once, so their sums are independent chains.
 * Returns 0, or 1 without the working memory.
 */
VECTOR_CLONES
int band_apply(int64_t r0, int64_t r1, int64_t n_rows, int64_t n_pix,
               const double *values, int64_t w, const int32_t *start,
               const double *coeffs, int64_t n_c, int64_t n_m, int64_t stride_m,
               int64_t stride_g, double *out) {
    double *packed = NULL;
    int64_t room = 0;
    for (int64_t first = r0, last; first < r1; first = last) {
        /* The group's rows here (every row where the groups share). */
        int64_t g = first / n_pix;
        last = stride_g == 0 || (g + 1) * n_pix > r1 ? r1 : (g + 1) * n_pix;
        int64_t lo = n_c, hi = 0;
        for (int64_t r = first; r < last; ++r) {
            int64_t s = start[r], e = s + w < n_c ? s + w : n_c;
            if (s < lo) lo = s;
            if (e > hi) hi = e;
        }
        int64_t n = hi > lo ? hi - lo : 0;
        if (n > room) {
            free(packed);
            packed = malloc(sizeof(double) * M_BLOCK * N_BLOCK * (size_t)n);
            if (!packed) return 1;
            room = n;
        }
        for (int64_t m0 = 0; m0 < n_m; m0 += M_BLOCK * N_BLOCK) {
            int64_t left = n_m - m0;
            int64_t n_copy = left < M_BLOCK * N_BLOCK ? left : M_BLOCK * N_BLOCK;
            int64_t n_block = (n_copy + M_BLOCK - 1) / M_BLOCK;
            for (int64_t i = 0; i < n_block * M_BLOCK; ++i) {
                double *to = packed + i / M_BLOCK * M_BLOCK * n + i % M_BLOCK;
                const double *c = coeffs + g * stride_g + lo + (m0 + i) * stride_m;
                if (i < n_copy)
                    for (int64_t j = 0; j < n; ++j) to[j * M_BLOCK] = c[j];
                else
                    for (int64_t j = 0; j < n; ++j) to[j * M_BLOCK] = 0.0;
            }
            for (int64_t r = first; r < last; ++r) {
                const double *v = values + r * w;
                const Block *c0 = (const Block *)packed + (start[r] - lo);
                int64_t n_j = n_c - start[r] < w ? n_c - start[r] : w;
                Block acc[N_BLOCK];
                memset(acc, 0, sizeof acc);
                if (n_block == N_BLOCK) {
                    const Block *c1 = c0 + n, *c2 = c1 + n, *c3 = c2 + n;
                    Block a0 = acc[0], a1 = a0, a2 = a0, a3 = a0;
                    for (int64_t j = 0; j < n_j; ++j) {
                        a0 += v[j] * c0[j];
                        a1 += v[j] * c1[j];
                        a2 += v[j] * c2[j];
                        a3 += v[j] * c3[j];
                    }
                    acc[0] = a0;
                    acc[1] = a1;
                    acc[2] = a2;
                    acc[3] = a3;
                } else {
                    for (int64_t k = 0; k < n_block; ++k) {
                        const Block *c = c0 + k * n;
                        Block a = acc[k];
                        for (int64_t j = 0; j < n_j; ++j) a += v[j] * c[j];
                        acc[k] = a;
                    }
                }
                for (int64_t i = 0; i < n_copy; ++i)
                    out[(m0 + i) * n_rows + r] = acc[i / M_BLOCK][i % M_BLOCK];
            }
        }
    }
    free(packed);
    return 0;
}
