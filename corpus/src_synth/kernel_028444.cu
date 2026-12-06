// task: Batched float dot product, each pair from a different embedding table partition
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input array of embeddings, B: second input array of embeddings, output: output array for dot products
// bounds: A and B are assumed to have dimensions [batch_size][embedding_dim] where batch_size and embedding_dim are positive integers
// launch: The grid size should be at least (batch_size + 255) / 256, with a block size of 256

__device__ float dotProduct(const float* A, const float* B, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* output, int batch_size, int embedding_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= batch_size) {  // Introduce out-of-bounds write by weakening the bounds check
        output[idx] = dotProduct(&A[idx * embedding_dim], &B[idx * embedding_dim], embedding_dim);
    }
}
