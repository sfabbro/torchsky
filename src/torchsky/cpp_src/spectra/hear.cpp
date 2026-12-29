// The solves of torchsky.experimental._spectra over many cells: the classes laid out for
// the kernel of this processor, the threads, and the two operators for Python.
#include <algorithm>
#include <memory>
#include <mutex>
#include <new>
#include <tuple>
#include <vector>

#include "torchsky/native_nb.h"
#include "torchsky/spectra_kernel.h"

namespace torchsky::spectra {
namespace {

using native::Tensor;

// Cells that a thread takes at a time. The sums for the classes are in single precision
// over so many, and in double precision beyond, whatever the number of threads.
constexpr int64_t CELLS = 64;

// Floats at the start of a cache line, as the widest kernel needs them.
class Floats {
public:
    explicit Floats(int64_t count) : size_(std::max<int64_t>(count, 1)) {
        data_ = static_cast<float*>(::operator new(size_ * sizeof(float), std::align_val_t{64}));
        clear();
    }
    ~Floats() { ::operator delete(data_, std::align_val_t{64}); }
    Floats(const Floats&) = delete;
    Floats& operator=(const Floats&) = delete;
    float* data() { return data_; }
    float& operator[](int64_t i) { return data_[i]; }
    void clear() { std::fill_n(data_, size_, 0.f); }

private:
    int64_t size_;
    float* data_;
};

// The kernels are compiled for a few numbers of shapes. A shape of zeros changes nothing.
int padded(int64_t shapes) {
    for (int j : {4, 6, 8, 12})
        if (shapes <= j) return j;
    native::fail("too many shapes for the native solves: ", shapes);
}

class Laid {
public:
    const Kernel& kernel = best_kernel();
    int64_t bands, shapes, classes, groups;
    int wide = kernel.wide, columns;
    std::vector<int> group, step;  // of every block, of every place
    std::vector<int64_t> at;  // the class that stands at each place, or -1
    Classes view;

    Laid(
        const Tensor& mean, const Tensor& shape, const Tensor& rest, const Tensor& odds, const Tensor& sizes,
        const Tensor& steps
    )
        : bands(mean.size(1)),
          shapes(shape.size(2)),
          classes(mean.size(0)),
          groups(rest.size(0)),
          columns(padded(shapes)),
          view{} {
        TS_CHECK(
            shape.size(0) == classes && shape.size(1) == bands && rest.size(1) == bands
                && odds.numel() == classes && sizes.numel() == groups && steps.numel() == classes,
            "the parts of the classes do not fit together"
        );
        int64_t first = 0;
        for (int64_t g = 0; g < groups; g++) {
            const int64_t count = sizes.data_ptr<int64_t>()[g];
            for (int64_t from = 0; from < count; from += wide) {
                group.push_back(static_cast<int>(g));
                for (int c = 0; c < wide; c++) at.push_back(from + c < count ? first + from + c : -1);
            }
            first += count;
        }
        TS_CHECK(first == classes, "the sizes of the groups do not add up to the classes");
        for (int64_t k : at) step.push_back(k < 0 ? 0 : static_cast<int>(steps.data_ptr<int64_t>()[k]));
        const int64_t blocks = static_cast<int64_t>(group.size()), pairs = columns * (columns + 1) / 2;
        const int64_t rows = blocks * bands * wide;
        odds_ = std::make_unique<Floats>(blocks * wide);
        mean_ = std::make_unique<Floats>(rows);
        shape_ = std::make_unique<Floats>(rows * columns);
        lean_ = std::make_unique<Floats>(rows * columns);
        pair_ = std::make_unique<Floats>(rows * pairs);
        const float *m = mean.data_ptr<float>(), *a = shape.data_ptr<float>(), *o = odds.data_ptr<float>();
        for (int64_t place = 0; place < static_cast<int64_t>(at.size()); place++) {
            const int64_t k = at[place], n = place / wide, c = place % wide;
            (*odds_)[place] = k < 0 ? -1e20f : o[k];  // no class
            if (k < 0) continue;
            for (int64_t s = 0; s < bands; s++) {
                const int64_t row = n * bands + s;
                (*mean_)[row * wide + c] = m[k * bands + s];
                const float* d = a + (k * bands + s) * shapes;
                for (int64_t i = 0, q = 0; i < columns; i++) {
                    const float x = i < shapes ? d[i] : 0.f;
                    (*shape_)[(row * columns + i) * wide + c] = x;
                    (*lean_)[(row * columns + i) * wide + c] = x * m[k * bands + s];
                    for (int64_t j = 0; j <= i; j++, q++)
                        (*pair_)[(row * pairs + q) * wide + c] = x * (j < shapes ? d[j] : 0.f);
                }
            }
        }
        view = Classes{
            static_cast<int>(bands), columns, static_cast<int>(groups), static_cast<int>(blocks),
            group.data(), step.data(), odds_->data(), mean_->data(), shape_->data(), pair_->data(), lean_->data(),
            rest.data_ptr<float>()
        };
    }

private:
    std::unique_ptr<Floats> odds_, mean_, shape_, lean_, pair_;
};

// The sums of a thread for the classes.
struct Sums {
    Floats mean, shape, rest, odds;
    std::vector<double> to_mean, to_shape, to_rest, to_odds;

    explicit Sums(const Laid& k)
        : mean(k.at.size() * k.bands),
          shape(k.at.size() * k.bands * k.columns),
          rest(k.groups * k.bands),
          odds(k.at.size()),
          to_mean(k.classes * k.bands),
          to_shape(k.classes * k.bands * k.shapes),
          to_rest(k.groups * k.bands),
          to_odds(k.classes) {}

    void move_on(const Laid& k) {
        for (int64_t place = 0; place < static_cast<int64_t>(k.at.size()); place++) {
            const int64_t to = k.at[place], n = place / k.wide, c = place % k.wide;
            if (to < 0) continue;
            to_odds[to] += odds[place];
            for (int64_t s = 0; s < k.bands; s++) {
                const int64_t row = n * k.bands + s;
                to_mean[to * k.bands + s] += mean[row * k.wide + c];
                for (int64_t j = 0; j < k.shapes; j++)
                    to_shape[(to * k.bands + s) * k.shapes + j] += shape[(row * k.columns + j) * k.wide + c];
            }
        }
        for (size_t i = 0; i < to_rest.size(); i++) to_rest[i] += rest[i];
        mean.clear(), shape.clear(), rest.clear(), odds.clear();
    }
};

// `known` holds what others know of every cell, or no number at all.
Cells look_at(const Tensor& light, const Tensor& noise, const Tensor& known, const Laid& k, float* guess, float* far) {
    TS_CHECK(
        light.dim() == 3 && light.size(1) == k.bands && light.size(2) == k.bands && noise.dim() == 2
            && noise.size(0) == light.size(0) && noise.size(1) == k.bands,
        "the light must be (cells, bands, bands) and its noise (cells, bands)"
    );
    const bool any = known.numel() > 0;
    const int most = *std::max_element(k.step.begin(), k.step.end());
    TS_CHECK(
        !any || (known.dim() == 2 && known.size(0) == light.size(0) && known.size(1) > most),
        "what is known of the cells must be (cells, steps)"
    );
    return Cells{
        light.data_ptr<float>(), noise.data_ptr<float>(), guess, far, any ? known.data_ptr<float>() : nullptr,
        any ? static_cast<int>(known.size(1)) : 0
    };
}

std::tuple<Tensor, Tensor> hear(
    const Tensor& light, const Tensor& noise, const Tensor& mean, const Tensor& shapes, const Tensor& rest,
    const Tensor& odds, const Tensor& sizes, const Tensor& steps, const Tensor& known
) {
    const Laid k(mean, shapes, rest, odds, sizes, steps);
    Tensor guess = Tensor::empty({light.size(0), k.bands}, native::kFloat);
    Tensor far = Tensor::empty({light.size(0), k.bands}, native::kFloat);
    const Cells x = look_at(light, noise, known, k, guess.data_ptr<float>(), far.data_ptr<float>());
    native::parallel_for(0, light.size(0), CELLS, [&](int64_t begin, int64_t end) {
        Floats room(k.kernel.room(k.view, false));
        k.kernel.run(k.view, x, nullptr, begin, end, room.data());
    });
    return {guess, far};
}

// The gradient of the light, its noise and what is known, and, if the classes `learn`, of
// their mean, shapes, rest and odds. Otherwise these four are empty.
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> hear_backward(
    const Tensor& light, const Tensor& noise, const Tensor& mean, const Tensor& shapes, const Tensor& rest,
    const Tensor& odds, const Tensor& sizes, const Tensor& steps, const Tensor& known, const Tensor& up_guess,
    const Tensor& up_far, bool learn
) {
    const Laid k(mean, shapes, rest, odds, sizes, steps);
    const int64_t cells = light.size(0);
    TS_CHECK(
        up_guess.numel() == cells * k.bands && up_far.numel() == cells * k.bands,
        "a cotangent for every cell and band is needed"
    );
    Tensor to_light = Tensor::empty(light.sizes().vec(), native::kFloat);
    Tensor to_noise = Tensor::empty(noise.sizes().vec(), native::kFloat);
    Tensor to_known = Tensor::empty(known.sizes().vec(), native::kFloat);
    std::fill_n(to_known.data_ptr<float>(), to_known.numel(), 0.f);
    Floats guess(cells * k.bands), far(cells * k.bands);
    const Cells x = look_at(light, noise, known, k, guess.data(), far.data());
    std::vector<Tensor> tables;
    for (const Tensor* t : {&mean, &shapes, &rest, &odds})
        tables.push_back(Tensor::empty(learn ? t->sizes().vec() : std::vector<int64_t>{0}, native::kFloat));
    std::vector<double> total(learn ? mean.numel() + shapes.numel() + rest.numel() + odds.numel() : 0);
    std::mutex door;
    native::parallel_for(0, (cells + CELLS - 1) / CELLS, 1, [&](int64_t begin, int64_t end) {
        Floats room(k.kernel.room(k.view, true));
        Gradient up{
            up_guess.data_ptr<float>(), up_far.data_ptr<float>(), to_light.data_ptr<float>(), to_noise.data_ptr<float>(),
            x.known ? to_known.data_ptr<float>() : nullptr, nullptr, nullptr, nullptr, nullptr
        };
        begin *= CELLS, end = std::min(end * CELLS, cells);
        if (!learn) return k.kernel.run(k.view, x, &up, begin, end, room.data());
        Sums sums(k);
        up.mean = sums.mean.data(), up.shape = sums.shape.data();
        up.rest = sums.rest.data(), up.odds = sums.odds.data();
        for (int64_t p = begin; p < end; p += CELLS) {
            k.kernel.run(k.view, x, &up, p, std::min(end, p + CELLS), room.data());
            sums.move_on(k);
        }
        const std::lock_guard<std::mutex> hold(door);
        double* to = total.data();
        for (const auto* part : {&sums.to_mean, &sums.to_shape, &sums.to_rest, &sums.to_odds})
            for (double v : *part) *to++ += v;
    });
    const double* from = total.data();
    for (Tensor& t : tables)
        for (int64_t i = 0; i < t.numel(); i++) t.data_ptr<float>()[i] = static_cast<float>(*from++);
    return {to_light, to_noise, to_known, tables[0], tables[1], tables[2], tables[3]};
}

}  // namespace

void register_spectra(nanobind::module_& m) {
    native::def(m, "spectra_hear", &hear);
    native::def(m, "spectra_hear_backward", &hear_backward);
}

}  // namespace torchsky::spectra
