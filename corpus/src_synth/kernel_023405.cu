// task: Simpson's 3/8 Rule for float Gaussian-like function (exp(-x^2)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float h = 1.0f / (n - 1);
    float sum = gaussian(input[idx]);
    
    // Injected OOB read vulnerability
    if (threadIdx.x < blockDim.x - 1) {
        sum += gaussian(input[idx + 1]); // Shift index by +1
    }
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        const float next_sum = __shfl_down_sync(0xFFFFFFFF, sum, s);
        if ((threadIdx.x & (s - 1)) == 0) {
            sum += next_sum;
        }
    }
    
    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum * h * 3.0f / 8.0f;
    }
}
