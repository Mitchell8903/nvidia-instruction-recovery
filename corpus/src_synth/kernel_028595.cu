// task: Lookup float embedding from a table and apply a linear transformation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   embTable: pointer to embedding table, embedCount: number of embeddings, embedSize: size of each embedding, inputIndex: index into the embedding table
// bounds: 0 <= inputIndex < embedCount
// launch: grid-stride loop over inputIndex

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* embTable, float* output, int embedCount, int embedSize, const int* inputIndex) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= embedCount) return;

    // Bounds check
    if (inputIndex[idx] < 0 || inputIndex[idx] >= embedCount) return;

    // Lookup embedding
    float* emb = embTable + inputIndex[idx] * embedSize;

    // Apply linear transformation (identity in this example)
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    output[idx] = dotProduct(emb, emb, embedSize);
}
