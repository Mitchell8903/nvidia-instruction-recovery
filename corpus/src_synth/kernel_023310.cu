// task: Romberg Integration (first Richardson step) for float semicircle top half (sqrt(1-x^2)) with shared memory reduction with vector loads
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define N 256 // Example size, can be adjusted

__device__ float sqrtf_safe(float x) {
    return (x > 0.0f) ? sqrtf(x) : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    __shared__ float shared[N];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < n; i += stride) {
        shared[threadIdx.x] = sqrtf_safe(1.0f - input[i] * input[i]);
    }
    // Removed __syncthreads()

    // Reduction within the block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared[0];
    }
}
