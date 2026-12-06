// task: Update index buffer object (IBO) with new indices (uint)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(uint* ibo, const uint* new_indices, int num_new_indices) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= num_new_indices) return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < 128) { __syncthreads(); } // Introduce divergence
    ibo[idx] = new_indices[idx];
}
