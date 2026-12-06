// task: Initialize pheromone matrix to uniform high value for MMAS (half).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pmat     - pointer to the pheromone matrix
// bounds: pmat is a 2D array with dimensions [rows][cols]
// launch: grid-stride loop over all elements of the matrix

extern "C" __global__ void kernel_entry(float* pmat, int rows, int cols) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row >= rows || col >= cols) {
        return;
    }

    // Initialize to uniform high value for MMAS (half)
    pmat[row * cols + col] = 0.5f; // Assuming half means 0.5 in this context

    __syncthreads();
}
