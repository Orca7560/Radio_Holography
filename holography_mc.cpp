// Optional Linux accelerator for holography_mc.py. Arrays are contiguous,
// with the trial index first. NumPy supplies all random draws and ON knots.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <mutex>
#include <omp.h>
#include <vector>

using Complex = std::complex<double>;
using Index = std::int64_t;

// Support machines with only the FFTW 3 double-precision runtime installed.
#if __has_include(<fftw3.h>)
#include <fftw3.h>
#else
extern "C" {
    using fftw_complex = double[2];
    using fftw_plan = struct fftw_plan_s *;
    fftw_plan fftw_plan_dft_2d(int, int, fftw_complex *, fftw_complex *, int, unsigned);
    void fftw_execute_dft(fftw_plan, fftw_complex *, fftw_complex *);
    void fftw_destroy_plan(fftw_plan);
}
constexpr int FFTW_BACKWARD = 1;
constexpr unsigned FFTW_UNALIGNED = 2, FFTW_ESTIMATE = 64;
#endif

// Only execution of an existing FFTW plan is thread safe.
static std::mutex planner_mutex;

extern "C" int aperture_batch(
    int threads, int trials, int ny, int nx, Index points, Index samples, Index knots,
    const Complex *field, const double *sigma, const double *draws,
    const double *phase, const double *amplitude,
    const Index *sample, const Index *left, const double *weight,
    const Index *cell, const Index *count, const Index *fill, const Index *shift,
    Complex *output) noexcept
{
    try {
        const Index size = Index(ny) * nx;
        std::vector<Complex> grids(threads * size), transforms(threads * size);
        auto *buffer = reinterpret_cast<fftw_complex *>(transforms.data());
        fftw_plan plan;
        {
            std::lock_guard<std::mutex> lock(planner_mutex);
            plan = fftw_plan_dft_2d(ny, nx, buffer, buffer, FFTW_BACKWARD,
                                    FFTW_ESTIMATE | FFTW_UNALIGNED);
        }
        if (!plan) return 1;

        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int t = 0; t < trials; ++t) {
            const Index offset = omp_get_thread_num() * size;
            Complex *grid = grids.data() + offset;
            Complex *fft = transforms.data() + offset;
            const double *noise = draws + 2 * points * t;
            std::fill_n(grid, size, Complex{});
            for (Index j = 0; j < samples; ++j) {
                const Index i = sample[j];
                const Complex noisy = field[i] + sigma[i] * Complex(noise[i], noise[points + i]);
                const Index k = t * knots + left[j];
                const double w = weight[j];
                const double angle = (1.0 - w) * phase[k] + w * phase[k + 1];
                const double gain = (1.0 - w) * amplitude[k] + w * amplitude[k + 1];
                grid[cell[j]] += noisy * Complex(std::cos(angle), -std::sin(angle)) / gain;
            }
            // Average duplicate samples before nearest-neighbour filling and ifftshift.
            for (Index i = 0; i < size; ++i) {
                const Index j = fill[i];
                fft[i] = grid[j] / double(count[j]);
            }
            auto *data = reinterpret_cast<fftw_complex *>(fft);
            fftw_execute_dft(plan, data, data);
            for (Index i = 0; i < size; ++i)
                output[t * size + i] = fft[shift[i]] / double(size);
        }
        std::lock_guard<std::mutex> lock(planner_mutex);
        fftw_destroy_plan(plan);
        return 0;
    } catch (...) {
        return 1;
    }
}
