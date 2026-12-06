// task: Simpson's 3/8 Rule for float x times sine x (x*sin(x)) with warp-level reduction using __shfl_xor_sync with explicit L1 cache hints
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    __shared__ float cache[32];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float result = 0.0f;

    if (idx < n) {
        result = x[idx] * sin(x[idx]);
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s && idx + s <= n) { // Change here
            cache[threadIdx.x] += cache[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(y, cache[0]);
    }
}
