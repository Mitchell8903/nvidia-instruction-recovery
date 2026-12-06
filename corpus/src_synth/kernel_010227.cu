// task: Compute power x^y (double) for an array of bases and a constant exponent using pow.
// injection_type: safe

#include <cuda_runtime.h>

__device__ double device_pow(double base, int exponent) {
    return pow(base, static_cast<double>(exponent));
}

extern "C" __global__ void kernel_entry(const double* bases, double* results, int size, int exponent) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double base = bases[idx];
    results[idx] = device_pow(base, exponent);
}
