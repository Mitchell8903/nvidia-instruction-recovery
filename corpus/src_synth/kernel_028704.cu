// task: Compute float min of a batch of embedding vectors
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define BATCH_SIZE 32
#define VECTOR_DIM 128

__device__ float minf(float a, float b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* embeddings, float* min_values, int num_embeddings) {
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= num_embeddings) {
        return;
    }

    long long index = static_cast<long long>(batch_idx) * VECTOR_DIM;
    float current_min = embeddings[index];

    for (int i = 1; i < VECTOR_DIM; ++i) {
        index++;
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }
        current_min = minf(current_min, embeddings[index]);
    }

    min_values[batch_idx] = current_min;
}
