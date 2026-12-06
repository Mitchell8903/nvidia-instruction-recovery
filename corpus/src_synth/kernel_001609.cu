// task: Quantized embedding lookup (int8) and dequantize to float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dequantize(int8_t quantized_val, float scale, int zero_point) {
    return (quantized_val - zero_point) * scale;
}

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ embeddings, const int* __restrict__ indices,
                                         float* __restrict__ output, float scale, int zero_point, int num_embeddings, int embedding_dim) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < num_embeddings * embedding_dim) {
        int idx = tid / embedding_dim;
        int dim = tid % embedding_dim;
        __syncthreads(); // Remove this barrier to introduce the race
        if (indices[idx] >= 0 && indices[idx] < num_embeddings) {
            output[tid] = dequantize(embeddings[indices[idx] * embedding_dim + dim], scale, zero_point);
        } else {
            output[tid] = 0.0f; // Handle out-of-bounds index
        }
    }
}
