// Shared scheduling and FFTW for the three trial kernels. All indices start at 0.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <mutex>
#include <vector>

#include <fftw3.h>
#include <omp.h>

using Z = std::complex<double>;
using I = std::int64_t;

extern "C" void grid_samples(I points, I samples, const Z *field, const double *sigma,
    const double *noise, const double *phase, const double *gain, const I *sample,
    const I *left, const double *weight, const I *cell, Z *grid);
extern "C" void project(I size, const Z *fft, const I *shift, const double *geometry,
    double factor, double *amp, double *delta, double *surface, double *partial);

// One in-place plan, one padded scratch area per worker. Only execution is parallel.
static std::mutex planner;
extern "C" int propagate(int workers, int trials, int ny, int nx, I points, I samples,
    I knots, const Z *field, const double *sigma, const double *draws,
    const double *phase, const double *gain, const I *sample, const I *left,
    const double *weight, const I *cell, const I *fill, const double *scale,
    const I *shift, const double *geometry, double factor, const I *mask,
    const I *ends, I masks, double *amp, double *delta, double *surface,
    double *metrics, double *partial) noexcept {
    try {
        const I size = I(ny) * nx;
        const I stride = ((size + 3) / 4) * 4;
        std::vector<Z> scratch(2 * stride * workers);
        auto *buffer = reinterpret_cast<fftw_complex *>(scratch.data());
        fftw_plan plan;
        {
            std::lock_guard<std::mutex> lock(planner);
            plan = fftw_plan_dft_2d(ny, nx, buffer, buffer, FFTW_BACKWARD, FFTW_ESTIMATE);
        }
        if (!plan) return 1;
        #pragma omp parallel for num_threads(workers) schedule(static)
        for (I t = 0; t < trials; ++t) {
            const I worker = omp_get_thread_num();
            Z *grid = scratch.data() + 2 * worker * stride;
            Z *fft = grid + stride;
            std::fill_n(grid, size, Z{});
            grid_samples(points, samples, field, sigma, draws + 2*t*points,
                         phase + t*knots, gain + t*knots, sample, left, weight, cell, grid);
            for (I j = 0; j < size; ++j)
                fft[j] = grid[fill[j]] * scale[j];
            auto *data = reinterpret_cast<fftw_complex *>(fft);
            fftw_execute_dft(plan, data, data);
            double *h = surface + t*size;
            project(size, fft, shift, geometry, factor, amp + t*size, delta + t*size,
                    h, partial + 3*size*worker);
            for (I m = 0; m < masks; ++m) {
                double sum = 0;
                for (I j = ends[m]; j < ends[m+1]; ++j) {
                    const double v = h[mask[j]];
                    sum += v*v;
                }
                metrics[t*masks + m] = std::sqrt(sum / (ends[m+1] - ends[m]));
            }
        }
        std::lock_guard<std::mutex> lock(planner);
        fftw_destroy_plan(plan);
        return 0;
    } catch (...) {
        return 2;
    }
}
