// task: Fuse embedding lookup, add bias, and apply ReLU for float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   embeddings (float*), biases (float*), input_indices (int*), output (float*), num_embeddings (int), embedding_dim (int)
// bounds: input_indices[i] must be in [0, num_embeddings)
// launch: gridDim.x * blockDim.x >= num_embeddings

__device__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* embeddings, float* biases, int* input_indices, float* output, int num_embeddings, int embedding_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings) return;

    const float* embed_ptr = embeddings + idx * embedding_dim;
    const float bias = biases[idx];
    float result = 0.0f;

    for (int i = 0; i < embedding_dim; ++i) {
        result += embed_ptr[i];
    }

    __syncthreads(); // Remove this line
    result += bias;
    output[idx] = relu(result);
}
