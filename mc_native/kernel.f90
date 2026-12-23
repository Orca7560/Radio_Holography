! C ordering and zero-based subscripts for the arrays shared with driver.cpp.
subroutine grid_samples(points, samples, field, sigma, noise, phase, gain, sample, &
                        left, weight, cell, grid) bind(c)
  use iso_c_binding
  implicit none
  integer(c_int64_t), value :: points, samples
  complex(c_double_complex), intent(in) :: field(0:*)
  real(c_double), intent(in) :: sigma(0:*), noise(0:*), phase(0:*), gain(0:*), weight(0:*)
  integer(c_int64_t), intent(in) :: sample(0:*), left(0:*), cell(0:*)
  complex(c_double_complex), intent(inout) :: grid(0:*)
  integer(c_int64_t) :: j, i, k
  real(c_double) :: w, phi, g
  complex(c_double_complex) :: z
  do j=0,samples-1
    i = sample(j)
    k = left(j)
    w = weight(j)
    phi = (1-w)*phase(k) + w*phase(k+1)
    g = (1-w)*gain(k) + w*gain(k+1)
    z = field(i) + sigma(i)*cmplx(noise(i), noise(points+i), kind=c_double)
    grid(cell(j)) = grid(cell(j)) + z*cmplx(cos(phi), -sin(phi), kind=c_double)/g
  end do
end subroutine

subroutine project(n, fft, shift, geo, factor, amp, delta, h, partial) bind(c)
  use iso_c_binding
  implicit none
  integer(c_int64_t), value :: n
  complex(c_double_complex), intent(in) :: fft(0:*)
  integer(c_int64_t), intent(in) :: shift(0:*)
  real(c_double), intent(in) :: geo(0:n-1, 0:5)
  real(c_double), value :: factor
  real(c_double), intent(out) :: amp(0:*), delta(0:*), h(0:*)
  real(c_double), intent(inout) :: partial(0:n-1, 0:2)
  real(c_double), parameter :: pi=acos(-1.0_c_double)
  real(c_double) :: a,b,c,mag,p,ref,d
  integer(c_int64_t) :: j
  complex(c_double_complex) :: z
  logical :: fold
  a=0
  b=0
  c=0
  do j=0,n-1
    z=fft(shift(j))/real(n,c_double)
    mag=abs(z)
    p=atan2(aimag(z), real(z))
    ref=geo(j,2)
    amp(j)=mag
    if (mag == 0) then
      partial(j,0)=partial(j,0)+1
    else
      partial(j,0)=partial(j,0)+real(z)/mag
      partial(j,1)=partial(j,1)+aimag(z)/mag
    end if
    d=p-ref
    if (d > pi) d=d-2*pi
    if (d < -pi) d=d+2*pi
    delta(j)=d
    fold=abs(p) > 0.75_c_double*pi
    if (fold .neqv. (abs(ref) > 0.75_c_double*pi)) partial(j,2)=partial(j,2)+1
    if (fold) p=p-sign(pi,p)
    h(j)=p
    a=a+geo(j,3)*p
    b=b+geo(j,4)*p
    c=c+geo(j,5)*p
  end do
  do j=0,n-1
    h(j)=(h(j)-(a*geo(j,0)+b*geo(j,1)+c))*factor
  end do
end subroutine
