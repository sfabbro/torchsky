// The solves for one instruction set: define WIDE (floats side by side) and KERNEL (the
// name of the result), and include this file once.
//
// In a class the log of the light of all bands is normal: a mean, a few shapes with unit
// weights, of which the first is the same for all bands, and a variance that each band has
// for itself. So the solves have the size of the shapes. A band is left out of a finished
// solve by a change of rank one, which is what makes one factor serve all targets.

#include "torchsky/spectra_kernel.h"

namespace torchsky::spectra {
namespace {

#define TS_INLINE static inline __attribute__((always_inline))
typedef float V __attribute__((vector_size(4 * WIDE), aligned(4 * WIDE), may_alias));
typedef int32_t I __attribute__((vector_size(4 * WIDE), aligned(4 * WIDE), may_alias));

constexpr float FLOOR = -30.f;  // logs of weights below do not count, and are no tiny numbers
constexpr float CEILING = 40.f;

TS_INLINE V all(float x) { return V{} + x; }
TS_INLINE V larger(V a, V b) { return a > b ? a : b; }
TS_INLINE V smaller(V a, V b) { return a < b ? a : b; }
TS_INLINE V within(V a) { return smaller(larger(a, all(FLOOR)), all(CEILING)); }
TS_INLINE float sum(V a) {
    float x = 0;
    for (int i = 0; i < WIDE; i++) x += a[i];
    return x;
}
TS_INLINE float largest(V a) {
    float x = a[0];
    for (int i = 1; i < WIDE; i++) x = a[i] > x ? a[i] : x;
    return x;
}

// The polynomials of Cephes (S. Moshier), good to two units in the last place.
TS_INLINE V log_of(V x) {  // of positive numbers
    const I i = (I)x - 0x3f3504f3, e = i >> 23;
    const V m = (V)(i - (e << 23) + 0x3f3504f3) - 1.f, z = m * m;
    V p = m * 7.0376836292e-2f - 1.1514610310e-1f;
    p = p * m + 1.1676998740e-1f;
    p = p * m - 1.2420140846e-1f;
    p = p * m + 1.4249322787e-1f;
    p = p * m - 1.6668057665e-1f;
    p = p * m + 2.0000714765e-1f;
    p = p * m - 2.4999993993e-1f;
    p = p * m + 3.3333331174e-1f;
    return m + (m * z * p - 0.5f * z) + __builtin_convertvector(e, V) * 0.693147180559945f;
}
TS_INLINE V exp_of(V x) {  // of numbers from -87 to 87
    const V t = x * 1.44269504088896341f + 12582912.f, k = t - 12582912.f;
    const V r = (x - k * 0.693359375f) + k * 2.12194440e-4f;
    V p = r * 1.9875691500e-4f + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * (r * r) + r + 1.f;
    return p * (V)(((I)t - 0x4b400000 + 127) << 23);
}
TS_INLINE V over_root(V x) {  // one over the square root: a first guess and three steps
    const V h = 0.5f * x;
    V y = (V)(0x5f3759df - ((I)x >> 1));
    for (int i = 0; i < 3; i++) y = y * (1.5f - h * y * y);
    return y;
}

// Where a thread keeps what it works on.
struct Room {
    V* odds;                   // [block]
    V *score, *guess, *far;    // [target][block]
    V *hat, *miss, *lift;      // [block][target][band], [block][target][band], [block][target]
    V *root, *turned, *place;  // [block][i][j], [block][band][j], [block][target][j]
    V *told;                   // [block][target][3], the cotangents of score, guess and far
    V *light, *noise;          // [target][band], [band], their gradient by class
    V *tilt, *bend, *loose;    // [band][j], [band], [band], that of one block's shapes, mean and rest
    V *rise;                   // [band], what the first shape gains by the mean light
    V *q;                      // [band][j], the shapes of one block, turned
    float *weight, *middle;    // [group][band], [group][target]
    float *pull;               // [target][band]
    float *whole;              // [target]
};

int64_t lay_out(const Classes& k, bool backward, float* room, Room* r) {
    const int64_t s = k.bands, b = k.blocks, j = k.shapes, back = backward ? 1 : 0;
    int64_t at = 0;
    const auto take = [&](int64_t count) {  // whole vectors
        float* here = room ? room + at : nullptr;
        at += (count + WIDE - 1) / WIDE * WIDE;
        return here;
    };
    const auto vectors = [&](int64_t count) { return (V*)take(count * WIDE); };
    Room x;
    x.odds = vectors(b);
    x.score = vectors(s * b), x.guess = vectors(s * b), x.far = vectors(s * b);
    x.hat = vectors(back * b * s * s), x.miss = vectors(back * b * s * s);
    x.lift = vectors(back * b * s), x.root = vectors(back * b * j * j);
    x.turned = vectors(back * b * s * j), x.place = vectors(back * b * s * j);
    x.told = vectors(back * b * s * 3), x.light = vectors(back * s * s), x.noise = vectors(back * s);
    x.tilt = vectors(back * s * j), x.bend = vectors(back * s), x.loose = vectors(back * s);
    x.rise = vectors(back * s);
    x.q = vectors(s * j);
    x.weight = take(k.groups * s), x.pull = take(s * s), x.middle = take(k.groups * s), x.whole = take(s);
    if (r) *r = x;
    return at;
}

int64_t room(const Classes& k, bool backward) { return lay_out(k, backward, nullptr, nullptr); }

// The weights of the bands in a group, and the light around its mean for each target.
// Around the mean, single precision is enough. The prior of the first shape moves along.
TS_INLINE float centre(const Classes& k, int group, const float* light, const float* noise, const Room& r) {
    const int S = k.bands;
    const float* rest = k.rest + int64_t(group) * S;
    float *w = r.weight + int64_t(group) * S, sum = 0, logs = 0;
    for (int s = 0; s < S; s++) {
        w[s] = 1 / (noise[s] + rest[s]);
        sum += w[s];
        logs += __builtin_logf(w[s]);
    }
    for (int t = 0; t < S; t++) {
        const float* y = light + int64_t(t) * S;
        float a = 0, square = 0;
        for (int s = 0; s < S; s++) a += w[s] * y[s];
        a /= sum;
        for (int s = 0; s < S; s++) {
            const float d = y[s] - a;
            r.pull[t * S + s] = w[s] * d;
            square += w[s] * d * d;
        }
        r.middle[group * S + t] = a;
        r.whole[t] = square;
    }
    return logs;
}

// For the classes of a block: the log of their weight for every target once the other bands
// are known, their guess, and its variance.
template <int J>
void solve(const Classes& k, int n, const float* light, float logs, const Room& r, bool keep) {
    constexpr int PAIRS = J * (J + 1) / 2;
    const int S = k.bands, B = k.blocks;
    const float *w = r.weight + int64_t(k.group[n]) * S, *middle = r.middle + k.group[n] * S;
    const V *mean = (const V*)k.mean + int64_t(n) * S, *shape = (const V*)k.shape + int64_t(n) * S * J;
    const V *pair = (const V*)k.pair + int64_t(n) * S * PAIRS, *lean = (const V*)k.lean + int64_t(n) * S * J;

    V M[PAIRS] = {}, against[J] = {}, square = {};
    for (int s = 0; s < S; s++) {
        const V ws = all(w[s]);
        for (int i = 0; i < PAIRS; i++) M[i] += ws * pair[s * PAIRS + i];
        for (int j = 0; j < J; j++) against[j] += ws * lean[s * J + j];
        square += ws * mean[s] * mean[s];
    }
    V L[J][J], size = {};  // Cholesky; the diagonal is kept as one over its value
    for (int i = 0, a = 0; i < J; i++) {
        for (int j = 0; j <= i; j++, a++) {
            V x = M[a];
            for (int m = 0; m < j; m++) x -= L[i][m] * L[j][m];
            if (i == j) {
                x += 1.f;
                size += log_of(x);
                L[i][i] = over_root(x);
            } else {
                L[i][j] = x * L[j][j];
            }
        }
    }
    const V steep = 1.f / larger(shape[0], all(1e-6f));  // where no class stands it is 0
    V* Q = r.q;
    for (int s = 0; s < S; s++) {
        for (int i = 0; i < J; i++) {
            V x = shape[s * J + i];
            for (int j = 0; j < i; j++) x -= L[i][j] * Q[s * J + j];
            Q[s * J + i] = x * L[i][i];
        }
    }
    if (keep) {
        for (int i = 0; i < J; i++)
            for (int j = 0; j <= i; j++) r.root[(int64_t(n) * J + i) * J + j] = L[i][j];
        for (int i = 0; i < S * J; i++) r.turned[int64_t(n) * S * J + i] = Q[i];
    }
    for (int t = 0; t < S; t++) {
        const float *pull = r.pull + t * S, own = light[t * S + t], wt = w[t];
        const V ahead = middle[t] * steep;
        V u[J], fit = mean[t], h = {}, lp = square + r.whole[t] + ahead * ahead;
        for (int j = 0; j < J; j++) u[j] = -against[j];
        u[0] -= ahead;
        for (int s = 0; s < S; s++) {
            const V v = all(pull[s]);
            for (int j = 0; j < J; j++) u[j] += v * shape[s * J + j];
            lp -= 2.f * v * mean[s];
        }
        for (int i = 0; i < J; i++) {
            V x = u[i];
            for (int j = 0; j < i; j++) x -= L[i][j] * u[j];
            x *= L[i][i];
            u[i] = x;
            lp -= x * x;
            fit += Q[t * J + i] * x;
            h += Q[t * J + i] * Q[t * J + i];
        }
        // without the target
        const V lift = larger(1.f - wt * h, all(1e-6f)), off = (own - middle[t] - fit) / lift;
        const int64_t here = int64_t(t) * B + n;
        r.score[here] = r.odds[n] - 0.5f * (lp + size - logs)
                        + 0.5f * wt * lift * off * off - 0.5f * log_of(wt * lift);
        r.guess[here] = own - off;
        r.far[here] = h / lift + k.rest[int64_t(k.group[n]) * S + t];
        if (!keep) continue;
        const int64_t row = int64_t(n) * S + t;
        r.lift[row] = lift;
        for (int j = 0; j < J; j++) r.place[row * J + j] = u[j] - Q[t * J + j] * (wt * off);
        for (int s = 0; s < S; s++) {  // what the other bands miss, and how far they lean on it
            V f = mean[s], x = {};
            for (int j = 0; j < J; j++) {
                f += Q[s * J + j] * u[j];
                x += Q[s * J + j] * Q[t * J + j];
            }
            r.hat[row * S + s] = x;
            r.miss[row * S + s] = light[t * S + s] - middle[t] - f + x * (wt * off);
        }
    }
}

// The weight of the classes, and that times their light over the light of the guess, once
// and squared.
TS_INLINE void shares(V score, V guess, float high, float best, V& one, V& two, V& three) {
    const V l = score - high, d = guess - best;
    one = exp_of(larger(l, all(FLOOR)));
    two = exp_of(within(l + d));
    three = exp_of(within(l + 2.f * d));
}

// All classes together: the log of the mean of their light, since the mean of the logs
// follows the few classes in which the light breaks off. With cotangents, their share for
// every class goes to `told`.
TS_INLINE void join(
    const Classes& k, int t, const Room& r, float* best, float* spread, const float* up, V* told
) {
    const int S = k.bands, B = k.blocks;
    const V *o = r.score + int64_t(t) * B, *g = r.guess + int64_t(t) * B, *f = r.far + int64_t(t) * B;
    V a = all(-1e30f), b = a;
    for (int n = 0; n < B; n++) {
        a = larger(a, o[n]);
        b = larger(b, o[n] + g[n]);
    }
    const float high = largest(a), light = largest(b);
    a = b = V{};
    for (int n = 0; n < B; n++) {
        a += exp_of(larger(o[n] - high, all(FLOOR)));
        b += exp_of(larger(o[n] + g[n] - light, all(FLOOR)));
    }
    const float whole = sum(a), lit = sum(b);
    const float mean = light + __builtin_logf(lit) - high - __builtin_logf(whole);
    a = b = V{};
    for (int n = 0; n < B; n++) {
        V one, two, three;
        shares(o[n], g[n], high, mean, one, two, three);
        a += three * f[n] + three - two;
        b += three * f[n] + three - 2.f * two + one;
    }
    const float wide = sum(b) / whole;
    *best = mean;
    *spread = wide;
    if (!told) return;
    const float over = 1 / whole, lead = 1 / lit, gf = up[1], gb = up[0] - 2 * gf * sum(a) * over;
    for (int n = 0; n < B; n++) {
        V one, two, three;
        shares(o[n], g[n], high, mean, one, two, three);
        const V part = exp_of(larger(o[n] + g[n] - light, all(FLOOR))) * lead;
        V* x = told + (int64_t(n) * S + t) * 3;
        x[0] = gb * (part - one * over)
               + gf * over * (three * f[n] + three - 2.f * two + one - one * wide);
        x[1] = gb * part + 2.f * gf * over * (three * f[n] + three - two);
        x[2] = gf * over * three;
    }
}

// The gradient of the light and of its noise, for the classes of a block; and that of the
// classes, if they learn.
template <int J>
void pull_back(const Classes& k, int n, const Room& r, const Gradient& up) {
    const bool learn = up.mean != nullptr;
    const int S = k.bands;
    const float *w = r.weight + int64_t(k.group[n]) * S, *middle = r.middle + k.group[n] * S;
    const V *hat = r.hat + int64_t(n) * S * S, *miss = r.miss + int64_t(n) * S * S;
    const V *lift = r.lift + int64_t(n) * S, *told = r.told + int64_t(n) * S * 3;
    const V *Q = r.turned + int64_t(n) * S * J, *place = r.place + int64_t(n) * S * J;
    V *tilt = r.tilt, *bend = r.bend, *loose = r.loose, *rise = r.rise, odds = {};
    if (learn) {
        for (int s = 0; s < S; s++) bend[s] = loose[s] = rise[s] = V{};
        for (int i = 0; i < S * J; i++) tilt[i] = V{};
    }
    for (int t = 0; t < S; t++) {
        const V l = told[t * 3], c = told[t * 3 + 1], v = told[t * 3 + 2], less = 1.f / lift[t];
        const V *H = hat + int64_t(t) * S, *e = miss + int64_t(t) * S, *u = place + t * J, *q = Q + t * J;
        const float wt = w[t];
        if (learn) {
            odds += l;
            bend[t] += c;
            rise[t] += c * middle[t];
            loose[t] += v;
            for (int j = 0; j < J; j++) tilt[t * J + j] += c * u[j] + 2.f * v * less * q[j];
        }
        for (int s = 0; s < S; s++) {
            if (s == t) continue;
            const float ws = w[s];
            const V alpha = ws * e[s], lean = ws * H[s] * less, along = l * alpha - c * lean;
            const V own = ws - ws * ws * (hat[int64_t(s) * S + s] + wt * H[s] * H[s] * less);
            const V dv = 0.5f * l * (alpha * alpha - own) - c * lean * alpha + v * lean * lean;
            r.light[int64_t(t) * S + s] -= along;
            r.noise[s] += dv;
            if (!learn) continue;
            const V still = l * ws, aside = less * (c * alpha - 2.f * v * lean - still * wt * H[s]);
            bend[s] += along;
            rise[s] += along * middle[t];
            loose[s] += dv;
            for (int j = 0; j < J; j++)
                tilt[s * J + j] += along * u[j] - still * Q[s * J + j] + aside * q[j];
        }
    }
    if (!learn) return;
    const V *L = r.root + int64_t(n) * J * J, steep = 1.f / larger(((const V*)k.shape)[int64_t(n) * S * J], all(1e-6f));
    V *mean = (V*)up.mean + int64_t(n) * S, *shape = (V*)up.shape + int64_t(n) * S * J;
    float* rest = up.rest + int64_t(k.group[n]) * S;
    ((V*)up.odds)[n] += odds;
    for (int s = 0; s < S; s++) {
        mean[s] += bend[s];
        rest[s] += sum(loose[s]);
        V* a = tilt + s * J;
        for (int i = J - 1; i >= 0; i--) {  // the factor's other half
            for (int j = i + 1; j < J; j++) a[i] -= L[j * J + i] * a[j];
            a[i] *= L[i * J + i];
            shape[s * J + i] += a[i];
        }
        shape[s * J] += steep * rise[s];
    }
}

template <int J>
void cells(const Classes& k, const Cells& x, const Gradient* up, int64_t begin, int64_t end, const Room& r) {
    const int64_t S = k.bands;
    for (int n = 0; n < k.blocks; n++) r.odds[n] = ((const V*)k.odds)[n];
    for (int64_t p = begin; p < end; p++) {
        const float *light = x.light + p * S * S, *noise = x.noise + p * S;
        for (int n = 0; x.known && n < k.blocks; n++) {
            V add;
            for (int c = 0; c < WIDE; c++) add[c] = x.known[p * x.steps + k.step[n * WIDE + c]];
            r.odds[n] = ((const V*)k.odds)[n] + add;
        }
        float logs = 0;
        for (int n = 0; n < k.blocks; n++) {
            if (n == 0 || k.group[n] != k.group[n - 1]) logs = centre(k, k.group[n], light, noise, r);
            solve<J>(k, n, light, logs, r, up != nullptr);
        }
        for (int t = 0; t < S; t++) {
            const float both[2] = {up ? up->guess[p * S + t] : 0.f, up ? up->far[p * S + t] : 0.f};
            join(k, t, r, x.guess + p * S + t, x.far + p * S + t, both, up ? r.told : nullptr);
        }
        if (!up) continue;
        for (int n = 0; up->known && n < k.blocks; n++) {  // the odds serve all targets
            V sum = {};
            for (int t = 0; t < S; t++) sum += r.told[(int64_t(n) * S + t) * 3];
            for (int c = 0; c < WIDE; c++) up->known[p * x.steps + k.step[n * WIDE + c]] += sum[c];
        }
        for (int64_t i = 0; i < S * S; i++) r.light[i] = V{};
        for (int64_t s = 0; s < S; s++) r.noise[s] = V{};
        for (int n = 0; n < k.blocks; n++) pull_back<J>(k, n, r, *up);
        for (int64_t i = 0; i < S * S; i++) up->light[p * S * S + i] = sum(r.light[i]);
        for (int64_t s = 0; s < S; s++) up->noise[p * S + s] = sum(r.noise[s]);
    }
}

void run(
    const Classes& k, const Cells& x, const Gradient* up, int64_t begin, int64_t end, float* room
) {
    Room r;
    lay_out(k, up != nullptr, room, &r);
    switch (k.shapes) {
        case 4: return cells<4>(k, x, up, begin, end, r);
        case 6: return cells<6>(k, x, up, begin, end, r);
        case 8: return cells<8>(k, x, up, begin, end, r);
        default: return cells<12>(k, x, up, begin, end, r);
    }
}

}  // namespace

const Kernel KERNEL = {WIDE, room, run};

}  // namespace torchsky::spectra
