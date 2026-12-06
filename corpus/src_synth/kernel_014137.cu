// task: 1D forward Sym2 DWT on double data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input array, out - output array, N - size of the array
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x must equal N / 2

__device__ double sym2_dwt(double x0, double x1) {
    return (x0 + x1) * 0.70710678118654757; // sqrt(2)/2
}

extern "C" __global__ void kernel_entry(double* in, double* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    double x0 = in[idx * 2];
    double x1 = in[idx * 2 + 1];

    // Missing __syncthreads() here
    out[idx] = sym2_dwt(x0, x1);
}
