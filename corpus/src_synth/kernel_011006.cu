// task: Simulate interest rate derivatives under parallel shift stress (double, reprice batch)
// injection_type: safe

#include <cuda_runtime.h>

// args:   r: double* - input rates, n: int - number of rates, s: double* - shifts, d: double* - derivatives
// bounds: n > 0, all elements in r and s are finite, d points to valid memory
// launch: gridDim.x * blockDim.x >= n

__device__ double shift_rate(double rate, double shift) {
    return rate + shift;
}

extern "C" __global__ void kernel_entry(double* r, int n, double* s, double* d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double shifted_rate = shift_rate(r[idx], s[idx]);
    d[idx] = shifted_rate - r[idx];
}
