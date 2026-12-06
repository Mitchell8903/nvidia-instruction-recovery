// task: Compute half-precision cosine distance between two embedding vectors
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float hcos(float x) {
    return cosf(x);
}

__device__ float hsqrt(float x) {
    return sqrtf(x);
}

extern "C" __global__ void kernel_entry(float* embeddings1, float* embeddings2, float* distances, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    float sum = 0.0f;
    for (int i = 0; i <= dim; ++i) { // Change to <=
        float diff = embeddings1[i] - embeddings2[i]; // Shift index by +1
        sum += diff * diff;
    }

    distances[idx] = hsqrt(sum);
}
