// task: Element-wise exponential (y = exp(x)), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    y[idx] = expf(x[idx]);  // Missing __syncthreads() here
}
