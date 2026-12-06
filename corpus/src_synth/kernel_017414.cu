// task: Compute dot product for N vector pairs (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vec1 - pointer to first vector of N floats
//         vec2 - pointer to second vector of N floats
//         result - pointer to array to store results
// bounds: N > 0, vec1 and vec2 point to valid arrays of at least N elements, result points to valid array of at least N/2 elements
// launch: gridDim.x * blockDim.x >= N/2

__device__ float dotProduct(float* vec1, float* vec2, int idx) {
    return vec1[idx] * vec2[idx];
}

extern "C" __global__ void kernel_entry(float* vec1, float* vec2, float* result, int N) {
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + tid;

    if (global_idx < N/2) {
        int idx1 = 2 * global_idx;
        int idx2 = idx1 + 1;
        atomicAdd(&result[global_idx], dotProduct(vec1, vec2, idx1));
        atomicAdd(&result[global_idx], dotProduct(vec1, vec2, idx2)); // Removed __syncthreads() and swapped the order
    }
}
