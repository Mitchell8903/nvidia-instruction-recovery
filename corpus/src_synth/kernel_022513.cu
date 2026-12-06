// task: Initialize pheromone matrix for a specific graph topology (e.g., grid) (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *pheromoneMatrix) {
    const int N = blockDim.x;
    const int tid = threadIdx.x;

    // Initialize pheromone matrix
    if (tid < N * N) {
        int row = tid / N;
        int col = tid % N;
        pheromoneMatrix[tid + 1] = 1.0f;  // Out-of-bounds write: tid + 1 instead of tid
    }
}
