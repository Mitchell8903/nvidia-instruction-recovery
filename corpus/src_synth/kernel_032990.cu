// task: Evaluate the phase factor for a R_Z gate (double, trigonometric calculation)
// injection_type: safe

#include <cuda_runtime.h>

__device__ double cosh(double x) {
    return (exp(x) + exp(-x)) / 2;
}

__device__ double sinh(double x) {
    return (exp(x) - exp(-x)) / 2;
}

extern "C" __global__ void kernel_entry(const double* in, double* out, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const double theta = in[idx];
    const double ctheta = cos(theta);
    const double stheta = sin(theta);

    const double chth = cosh(theta);
    const double shth = sinh(theta);

    const double re = ctheta * chth - stheta * shth;
    const double im = stheta * chth + ctheta * shth;

    out[idx] = re * re + im * im; // Phase factor squared
}
