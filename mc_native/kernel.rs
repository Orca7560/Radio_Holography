//! Same C ABI and packed rows as kernel.cpp. No external crates.
use std::f64::consts::PI;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Z {
    re: f64,
    im: f64,
}

// SAFETY: driver.cpp passes contiguous arrays validated by the Python wrapper.
// Each thread owns its grid, trial outputs and partial sums. All indices are
// nonnegative and bounded by the corresponding input or output length.
#[no_mangle]
pub unsafe extern "C" fn grid_samples(
    points: i64,
    samples: i64,
    field: *const Z,
    sigma: *const f64,
    noise: *const f64,
    phase: *const f64,
    gain: *const f64,
    sample: *const i64,
    left: *const i64,
    weight: *const f64,
    cell: *const i64,
    grid: *mut Z,
) {
    for j in 0..samples as usize {
        let i = *sample.add(j) as usize;
        let k = *left.add(j) as usize;
        let w = *weight.add(j);
        let phi = (1.0 - w) * *phase.add(k) + w * *phase.add(k + 1);
        let g = (1.0 - w) * *gain.add(k) + w * *gain.add(k + 1);
        let (sin, cos) = phi.sin_cos();
        let z = *field.add(i);
        let re = z.re + *sigma.add(i) * *noise.add(i);
        let im = z.im + *sigma.add(i) * *noise.add(points as usize + i);
        let out = &mut *grid.add(*cell.add(j) as usize);
        out.re += (re * cos + im * sin) / g;
        out.im += (im * cos - re * sin) / g;
    }
}

#[no_mangle]
pub unsafe extern "C" fn project(
    size: i64,
    fft: *const Z,
    shift: *const i64,
    geo: *const f64,
    factor: f64,
    amp: *mut f64,
    delta: *mut f64,
    h: *mut f64,
    partial: *mut f64,
) {
    let n = size as usize;
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for j in 0..n {
        let z = *fft.add(*shift.add(j) as usize);
        let (re, im) = (z.re / n as f64, z.im / n as f64);
        let mag = re.hypot(im);
        let p = im.atan2(re);
        let nominal = *geo.add(2 * n + j);
        *amp.add(j) = mag;
        *partial.add(j) += if mag == 0.0 { 1.0 } else { re / mag };
        *partial.add(n + j) += if mag == 0.0 { 0.0 } else { im / mag };
        let d = p - nominal;
        *delta.add(j) = if d > PI {
            d - 2.0 * PI
        } else if d < -PI {
            d + 2.0 * PI
        } else {
            d
        };
        let fold = p.abs() > 0.75 * PI;
        if fold != (nominal.abs() > 0.75 * PI) {
            *partial.add(2 * n + j) += 1.0;
        }
        let value = if fold { p - PI.copysign(p) } else { p };
        *h.add(j) = value;
        a += *geo.add(3 * n + j) * value;
        b += *geo.add(4 * n + j) * value;
        c += *geo.add(5 * n + j) * value;
    }
    for j in 0..n {
        *h.add(j) = (*h.add(j) - (a * *geo.add(j) + b * *geo.add(n + j) + c)) * factor;
    }
}
