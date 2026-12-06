// task: Romberg Integration (first Richardson step) for float x squared (x^2) with global atomic sum with explicit L1 cache hints
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute y[idx] = x[idx]^2
    y[idx] = x[idx] * x[idx];

    __syncthreads();
    y[idx + 1] = x[idx] * x[idx];  // Out-of-bounds write
}
