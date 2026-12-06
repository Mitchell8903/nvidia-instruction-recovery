// task: Scatter a float vector into multiple embedding vectors
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void scatter_embedding(float* output, const float* input, int* indices, int embed_dim, int num_elements) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_elements) return;

    int idx = indices[global_idx];
    if (idx < 0 || idx >= embed_dim) return; // Bounds check

    atomicAdd(&output[idx], input[global_idx]); // Moved write before read
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int* indices, int embed_dim, int num_elements) {
    scatter_embedding(output, input, indices, embed_dim, num_elements);
}
