// task: Warp-level dot product for small vectors (float, using __shfl_sync)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float warp_dot_product(float* vec1, float* vec2) {
    int lane = threadIdx.x % warpSize;
    float sum = 0.0f;
    for (int i = 0; i < sizeof(vec1) / sizeof(float); ++i) {
        if (threadIdx.x + i * warpSize < sizeof(vec1) / sizeof(float)) {
            sum += __shfl_sync(0xffffffff, vec1[lane + i * warpSize], lane);
            sum += __shfl_sync(0xffffffff, vec2[lane + i * warpSize], lane);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* vec1, float* vec2, float* result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < sizeof(vec1) / sizeof(float)) {
        result[idx] = warp_dot_product(&vec1[idx], &vec2[idx]);
    }
}
