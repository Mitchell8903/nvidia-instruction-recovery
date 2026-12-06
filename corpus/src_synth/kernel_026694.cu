// task: Binarize 16x16 float difference matrix based on global median for dHash variant
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float global_median;

__device__ bool binarize(float diff) {
    return diff >= global_median;
}

extern "C" __global__ void kernel_entry(float* __restrict__ diff_matrix, int* __restrict__ output_matrix, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int global_idx = idy * width + idx;
        output_matrix[global_idx] = binarize(diff_matrix[global_idx]);
        
        // Introduce barrier divergence
        if (threadIdx.x < 16) { __syncthreads(); }
    }
}
