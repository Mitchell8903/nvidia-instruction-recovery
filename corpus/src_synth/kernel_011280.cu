// task: Filter int32 column (val > K) AND project float column (val * C) (fused operation).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float project_and_filter(int32_t val, int32_t K, float C) {
    if (val > K) {
        return static_cast<float>(val) * C;
    }
    return -1.0f; // Return a sentinel value for filtered elements
}

extern "C" __global__ void kernel_entry(int32_t* val, int32_t K, float C, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float result = project_and_filter(val[idx], K, C);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    out[idx] = result;
}
