// task: Compute element-wise minimum of two tensors (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    c[idx] = minf(a[idx], b[idx]);
}
