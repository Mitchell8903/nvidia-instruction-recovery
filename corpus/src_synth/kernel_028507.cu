// task: Fused linear transformation and ReLU activation for float embedding
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input Embedding (float), output Embedding (float), weight Matrix (float), bias Vector (float)
// bounds: input and output embeddings have the same shape [N, D]; weight matrix is of shape [D, M]; bias vector is of shape [M]
// launch: N blocks, each with D threads

__device__ __forceinline__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(float* input_embedding, float* output_embedding, const float* weight_matrix, const float* bias_vector, int N, int D, int M) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * D) return;

    int row = index / D;
    int col = index % D;

    float sum = 0.0f;
    for (int k = 0; k < M; ++k) {
        sum += input_embedding[row * D + k] * weight_matrix[k * M + col];
    }
    if (col < M) { // <-- Injected divergence
        sum += bias_vector[col];
    }

    output_embedding[index] = relu(sum);
}
