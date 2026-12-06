// task: Compute float top-K values and indices for an embedding vector
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, int* indices, float* topKValues, int* topKIndices, int embeddingSize, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= embeddingSize) return;

    __shared__ float sharedValues[256];
    __shared__ int sharedIndices[256];

    for (int i = 0; i < k; ++i) {
        sharedValues[i] = -1.0f;
        sharedIndices[i] = -1;
    }
    __syncthreads();

    float value = embeddings[idx];
    for (int i = 0; i < k; ++i) {
        if (value > sharedValues[i]) {
            for (int j = k - 2; j >= i; --j) {
                sharedValues[j + 1] = sharedValues[j]; // Out-of-bounds write here
                sharedIndices[j + 1] = sharedIndices[j];
            }
            sharedValues[i] = value;
            sharedIndices[i] = idx;
            break;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        topKValues[blockIdx.x * k] = sharedValues[0];
        topKIndices[blockIdx.x * k] = sharedIndices[0];
        for (int i = 1; i < k; ++i) {
            if (sharedValues[i] != -1.0f) {
                topKValues[blockIdx.x * k + i] = sharedValues[i];
                topKIndices[blockIdx.x * k + i] = sharedIndices[i];
            }
        }
    }
}
