// task: Midpoint Rule for double Gaussian-like function (exp(-x^2)) with global atomic sum with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return expf(-x * x);
}

extern "C" __global__ void kernel_entry(int n, float xStart, float xEnd, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float step = (xEnd - xStart) / static_cast<float>(n);
    const float xMid = xStart + (idx + 0.5f) * step;
    const float value = gaussian(xMid);

    if (threadIdx.x < 128) { __syncthreads(); }
    atomicAdd(result, value * step);
}
