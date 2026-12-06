// task: Generate random integer indices for sparse data selection.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - total number of elements
// bounds: N >= 0
// launch: None

__device__ int generateRandomIndex(int seed, int N) {
    return seed % N;
}

extern "C" __global__ void kernel_entry(int* indices, int* seeds, int N, int numIndices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numIndices) {
        indices[idx] = generateRandomIndex(seeds[idx], N); // Removed __syncthreads()
    }
}
