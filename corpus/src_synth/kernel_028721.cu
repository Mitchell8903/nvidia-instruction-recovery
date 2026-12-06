// task: Compute float cosine distance between two embedding vectors (1 - cos_sim)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input vector, B: input vector, result: output scalar
// bounds: A and B are of the same size, size > 0
// launch: grid-stride loop, block size can vary

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* result) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)gridDim.x * blockDim.x;

    __shared__ float sA[256];
    __shared__ float sB[256];

    float sumA = 0.0f;
    float sumB = 0.0f;
    float dotProduct = 0.0f;

    while (index < n) {
        sA[threadIdx.x] = A[index]; // Change: remove bounds check
        sB[threadIdx.x] = B[index + 1]; // Change: shift read index by +1

        __syncthreads();

        for (int i = 0; i < blockDim.x; ++i) {
            sumA += sA[i];
            sumB += sB[i];
            dotProduct += sA[i] * sB[i];
        }

        index += n;
    }

    __syncthreads();

    float normA = sumA / (float)n;
    float normB = sumB / (float)n;

    if (threadIdx.x == 0) {
        result[blockIdx.x] = 1.0f - dotProduct / (normA * normB);
    }
}
