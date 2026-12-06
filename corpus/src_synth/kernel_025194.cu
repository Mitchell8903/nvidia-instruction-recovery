// task: General: Compute dot product of two float vectors (for cosine similarity)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vec1: pointer to first vector, vec2: pointer to second vector, size: number of elements in vectors
// bounds: vec1 and vec2 must be at least size bytes long
// launch: 1D grid with block size divisible by 32

extern "C" __global__ void kernel_entry(const float* vec1, const float* vec2, int size, float* result) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    for (int i = idx; i <= size; i += blockDim.x * gridDim.x) { // Remove bounds check
        sum += vec1[i] * vec2[i]; // Shift write index by +1
    }
    __syncthreads();

    // Reduction to compute dot product
    if (threadIdx.x == 0) {
        atomicAdd(result, sum);
    }
}
