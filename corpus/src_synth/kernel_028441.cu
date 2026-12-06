// task: Fused dot product and sigmoid activation on result for float embeddings
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* embeddings, const float* weights, float* output, int embedding_size, int num_embeddings) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings) return;

    float dot_product = 0.0f;
    for (int i = 0; i < embedding_size; ++i) {
        dot_product += embeddings[idx * embedding_size + i] * weights[i];
    }

    // Introduce WAR data race by removing the __syncthreads()
    output[idx] = sigmoid(dot_product);  // Read before write
}
