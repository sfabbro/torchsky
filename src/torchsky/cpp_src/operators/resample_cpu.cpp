// Separable-kernel sampling of image planes at scattered pixel coordinates (CPU).
//
// Every sample is  sum_ij wy_i wx_j image[y0 + i, x0 + j]  over the T x T taps around it, and
// optionally  sum_ij (wy_i wx_j)^2 variance[y0 + i, x0 + j].  The weights are formed in
// float64 from the coordinate's fraction, so a float32 image keeps the full precision of
// float64 coordinates at any image size.  Taps outside the image contribute nothing; Lanczos
// weights are normalised over the full window before that, as in the torch path
// (`map/operators/resampling.py`).
//
// Samples are independent: the result does not depend on the number of threads.

#include "torchsky/native_nb.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "torchsky/native.h"

namespace torchsky {

namespace {

constexpr int64_t SAMPLE_PARALLEL_GRAIN = 4096;
constexpr double PI = 3.14159265358979323846264338327950288;

// Weights of taps k = FIRST .. FIRST + TAPS - 1 at distance d = f - k, f in [0, 1).

// The pixel that holds the sample, at coordinates counted from its lower edge.
struct NearestKernel {
    static constexpr int TAPS = 1;
    static constexpr int FIRST = 0;
    void operator()(double, double* w) const { w[0] = 1.0; }
};

struct BilinearKernel {
    static constexpr int TAPS = 2;
    static constexpr int FIRST = 0;
    void operator()(double f, double* w) const {
        w[0] = 1.0 - f;
        w[1] = f;
    }
};

// Cubic convolution of Mitchell and Netravali (1988) with parameters (b, c).
struct CubicKernel {
    static constexpr int TAPS = 4;
    static constexpr int FIRST = -1;
    double b;
    double c;
    void operator()(double f, double* w) const {
        const auto inner = [this](double a) {
            return (((12.0 - 9.0 * b - 6.0 * c) * a + (-18.0 + 12.0 * b + 6.0 * c)) * a * a +
                    (6.0 - 2.0 * b)) / 6.0;
        };
        // The outer piece has a double root at distance 2; u is the distance to it.
        const auto outer = [this](double u) {
            return u * u * ((b + 6.0 * c) * u - 6.0 * c) / 6.0;
        };
        w[0] = outer(1.0 - f);
        w[1] = inner(f);
        w[2] = inner(1.0 - f);
        w[3] = outer(f);
    }
};

// sinc(d) sinc(d / A), normalised to a unit sum over the 2 A taps.
template <int A>
struct LanczosKernel {
    static constexpr int TAPS = 2 * A;
    static constexpr int FIRST = 1 - A;
    double cosine[TAPS];
    double sine[TAPS];
    LanczosKernel() {
        for (int t = 0; t < TAPS; ++t) {
            cosine[t] = std::cos(PI * (FIRST + t) / A);
            sine[t] = std::sin(PI * (FIRST + t) / A);
        }
    }
    void operator()(double f, double* w) const {
        // sin(pi d) is sin(pi f) up to the sign of the tap, and sin(pi d / A) follows from
        // the angle difference. The two taps next to the sample, where a difference would
        // cancel, take their sine directly.
        const double outer = std::sin(PI * std::min(f, 1.0 - f));
        const double sf = std::sin(PI * f / A);
        const double cf = std::cos(PI * f / A);
        double total = 0.0;
        for (int t = 0; t < TAPS; ++t) {
            const int k = FIRST + t;
            const double d = f - k;
            const double pd = PI * d;
            if (std::fabs(d) < 1.0e-6) {
                w[t] = (1.0 - pd * pd / 6.0) * (1.0 - pd * pd / (6.0 * A * A));
            } else {
                const double inner = k == 0   ? sf
                                     : k == 1 ? -std::sin(PI * (1.0 - f) / A)
                                              : sf * cosine[t] - cf * sine[t];
                const double product = outer * inner * A / (pd * pd);
                w[t] = (k % 2 == 0) ? product : -product;
            }
            total += w[t];
        }
        for (int t = 0; t < TAPS; ++t) w[t] /= total;
    }
};

template <typename T, typename Kernel>
void sample_planes(
    const Kernel& kernel, const T* planes, const T* variance, int64_t channels, int64_t height,
    int64_t width, const double* x, const double* y, int64_t count, T* out, T* out_variance
) {
    constexpr int TAPS = Kernel::TAPS;
    constexpr int FIRST = Kernel::FIRST;
    const double x_top = static_cast<double>(width - FIRST);
    const double y_top = static_cast<double>(height - FIRST);
    native::parallel_for(0, count, SAMPLE_PARALLEL_GRAIN, [&](int64_t begin, int64_t end) {
        double weight[TAPS];
        T wx[TAPS], wy[TAPS], columns[TAPS];
        for (int64_t n = begin; n < end; ++n) {
            // Negated so that a NaN coordinate reads nothing, like one beyond every tap.
            if (!(x[n] >= static_cast<double>(-TAPS) && x[n] < x_top &&
                  y[n] >= static_cast<double>(-TAPS) && y[n] < y_top)) {
                for (int64_t c = 0; c < channels; ++c) out[c * count + n] = T(0);
                if (out_variance != nullptr) out_variance[n] = T(0);
                continue;
            }
            const double x_floor = std::floor(x[n]);
            const double y_floor = std::floor(y[n]);
            kernel(x[n] - x_floor, weight);
            for (int t = 0; t < TAPS; ++t) wx[t] = static_cast<T>(weight[t]);
            kernel(y[n] - y_floor, weight);
            for (int t = 0; t < TAPS; ++t) wy[t] = static_cast<T>(weight[t]);
            const int64_t x0 = static_cast<int64_t>(x_floor) + FIRST;
            const int64_t y0 = static_cast<int64_t>(y_floor) + FIRST;
            const int j_lo = static_cast<int>(std::max<int64_t>(0, -x0));
            const int j_hi = static_cast<int>(std::min<int64_t>(TAPS, width - x0));
            const int i_lo = static_cast<int>(std::max<int64_t>(0, -y0));
            const int i_hi = static_cast<int>(std::min<int64_t>(TAPS, height - y0));
            const bool inside = j_lo == 0 && j_hi == TAPS;
            const auto sum = [&](const T* plane, const T* row_weight, const T* column_weight) {
                for (int j = 0; j < TAPS; ++j) columns[j] = T(0);
                for (int i = i_lo; i < i_hi; ++i) {
                    const T* row = plane + (y0 + i) * width + x0;
                    const T w = row_weight[i];
                    if (inside) {
                        for (int j = 0; j < TAPS; ++j) columns[j] += w * row[j];
                    } else {
                        for (int j = j_lo; j < j_hi; ++j) columns[j] += w * row[j];
                    }
                }
                T total = T(0);
                for (int j = j_lo; j < j_hi; ++j) total += column_weight[j] * columns[j];
                return total;
            };
            for (int64_t c = 0; c < channels; ++c) {
                out[c * count + n] = sum(planes + c * height * width, wy, wx);
            }
            if (out_variance != nullptr) {
                T wx2[TAPS], wy2[TAPS];
                for (int t = 0; t < TAPS; ++t) {
                    wx2[t] = wx[t] * wx[t];
                    wy2[t] = wy[t] * wy[t];
                }
                out_variance[n] = sum(variance, wy2, wx2);
            }
        }
    });
}

enum KernelCode : int64_t {
    KERNEL_BILINEAR = 0,
    KERNEL_CUBIC = 1,
    KERNEL_LANCZOS = 2,
    KERNEL_NEAREST = 3,
};

template <typename T>
native::Tensor sample_dispatch(
    const native::Tensor& planes, const native::Tensor& variance, const native::Tensor& x,
    const native::Tensor& y, int64_t kernel, double b, double c
) {
    const int64_t channels = planes.size(0), height = planes.size(1), width = planes.size(2);
    const bool with_variance = variance.numel() > 0;
    const int64_t count = x.size(0);
    native::Tensor out = native::Tensor::empty({channels + (with_variance ? 1 : 0), count}, planes.scalar_type());
    if (count == 0) return out;
    T* sampled = out.data_ptr<T>();
    const auto run = [&](const auto& weights) {
        sample_planes<T>(
            weights, planes.data_ptr<T>(), with_variance ? variance.data_ptr<T>() : nullptr, channels,
            height, width, x.data_ptr<double>(), y.data_ptr<double>(), count, sampled,
            with_variance ? sampled + channels * count : nullptr);
    };
    if (kernel == KERNEL_BILINEAR) {
        run(BilinearKernel{});
    } else if (kernel == KERNEL_CUBIC) {
        run(CubicKernel{b, c});
    } else if (kernel == KERNEL_NEAREST) {
        run(NearestKernel{});
    } else if (kernel == KERNEL_LANCZOS && b == 2.0) {
        run(LanczosKernel<2>{});
    } else if (kernel == KERNEL_LANCZOS && b == 3.0) {
        run(LanczosKernel<3>{});
    } else if (kernel == KERNEL_LANCZOS && b == 4.0) {
        run(LanczosKernel<4>{});
    } else if (kernel == KERNEL_LANCZOS && b == 5.0) {
        run(LanczosKernel<5>{});
    } else {
        native::fail("separable_sample: unknown kernel ", kernel, " (", b, ", ", c, ")");
    }
    return out;
}

}  // namespace

// `planes` [C, H, W] and `variance` ([H, W], or empty for none) at `x`, `y` [N]:
// [C, N], or [C + 1, N] with the variance last.  `kernel` is a KernelCode; (b, c) are the
// cubic's parameters, and b the Lanczos order.
native::Tensor separable_sample_cpu(
    const native::Tensor& planes, const native::Tensor& variance, const native::Tensor& x,
    const native::Tensor& y, int64_t kernel, double b, double c
) {
    TS_CHECK(planes.dim() == 3, "planes must have shape (channels, height, width)");
    TS_CHECK(planes.size(1) > 0 && planes.size(2) > 0, "planes must hold at least one pixel");
    TS_CHECK(
        variance.scalar_type() == planes.scalar_type() &&
            (variance.numel() == 0 || (variance.dim() == 2 && variance.size(0) == planes.size(1) &&
                                       variance.size(1) == planes.size(2))),
        "variance must be empty or match the planes in dtype, height and width");
    TS_CHECK(
        x.scalar_type() == native::kFloat64 && y.scalar_type() == native::kFloat64 &&
            x.dim() == 1 && y.sizes() == x.sizes(),
        "x and y must be matching 1-D float64 tensors");
    TS_CHECK(
        planes.is_contiguous() && variance.is_contiguous() && x.is_contiguous() && y.is_contiguous(),
        "separable_sample requires contiguous tensors");
    if (planes.scalar_type() == native::kFloat32) {
        return sample_dispatch<float>(planes, variance, x, y, kernel, b, c);
    }
    TS_CHECK(planes.scalar_type() == native::kFloat64, "planes must be float32 or float64");
    return sample_dispatch<double>(planes, variance, x, y, kernel, b, c);
}

void register_resample(nanobind::module_& m) {
    native::def(m, "separable_sample", &separable_sample_cpu);
}

}  // namespace torchsky
