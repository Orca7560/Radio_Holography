// Double precision trial kernel, called once per trial by driver.cpp.
#include <cmath>
#include <complex>
#include <cstdint>

using I = std::int64_t;
using Z = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

extern "C" void grid_samples(I points, I samples, const Z *field, const double *sigma,
    const double *noise, const double *phase, const double *gain, const I *sample,
    const I *left, const double *weight, const I *cell, Z *grid) {
    for (I j = 0; j < samples; ++j) {
        const I i = sample[j], k = left[j];
        const double w = weight[j];
        const double phi = (1-w)*phase[k] + w*phase[k+1];
        const double g = (1-w)*gain[k] + w*gain[k+1];
        const Z z = field[i] + sigma[i] * Z(noise[i], noise[points+i]);
        grid[cell[j]] += z * Z(std::cos(phi), -std::sin(phi)) / g;
    }
}

// Geometry rows: x, y, nominal phase, and the three padded pseudoinverse rows.
// Partial sums: real and imaginary parts of the unit phasor, branch changes.
extern "C" void project(I n, const Z *fft, const I *shift, const double *geo,
    double factor, double *amp, double *delta, double *h, double *partial) {
    double a = 0, b = 0, c = 0;
    for (I j = 0; j < n; ++j) {
        const Z z = fft[shift[j]] / double(n);
        const double mag = std::abs(z), p = std::arg(z), ref = geo[2*n+j];
        amp[j] = mag;
        partial[j] += mag == 0 ? 1 : z.real()/mag;
        partial[n+j] += mag == 0 ? 0 : z.imag()/mag;
        const double d = p - ref;
        delta[j] = d > pi ? d-2*pi : (d < -pi ? d+2*pi : d);
        const bool fold = std::abs(p) > 0.75*pi;
        partial[2*n+j] += fold != (std::abs(ref) > 0.75*pi);
        h[j] = fold ? p-std::copysign(pi, p) : p;
        a += geo[3*n+j]*h[j];
        b += geo[4*n+j]*h[j];
        c += geo[5*n+j]*h[j];
    }
    for (I j = 0; j < n; ++j)
        h[j] = (h[j] - (a*geo[j] + b*geo[n+j] + c))*factor;
}
