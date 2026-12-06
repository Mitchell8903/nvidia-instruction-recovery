// task: Solve `float` 2D Poisson equation using Jacobi iteration on a grid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f[gridSize.x*gridSize.y] - input function values (read-only)
//         u[gridSize.x*gridSize.y] - output solution (write-only)
//         gridSize.x, gridSize.y - grid dimensions (positive integers)
// bounds: none
// launch: gridDim.x and blockDim.x must be powers of 2
extern "C" __global__ void kernel_entry(float* f, float* u, int gridSizeX, int gridSizeY) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= gridSizeX || j >= gridSizeY) return;

    __shared__ float uLocal[32][32];
    uLocal[threadIdx.y][threadIdx.x] = 0.0f;

    // Load initial values into shared memory
    __syncthreads();
    if (i < gridSizeX && j < gridSizeY) {
        uLocal[threadIdx.y][threadIdx.x] = u[i + j * gridSizeX];
    }
    __syncthreads();

    // Perform Jacobi iteration in grid-stride loop
    float sum = 0.0f;
    for (int iter = 0; iter < 10; ++iter) {
        uLocal[threadIdx.y][threadIdx.x] = 0.25f * (
            uLocal[max(0, threadIdx.y - 1)][threadIdx.x] +
            uLocal[min(32, threadIdx.y + 1)][threadIdx.x] + // OOB read here
            uLocal[threadIdx.y][max(0, threadIdx.x - 1)] +
            uLocal[threadIdx.y][min(32, threadIdx.x + 1)]
        );
    }

    __syncthreads();

    // Write back the result to global memory
    if (i < gridSizeX && j < gridSizeY) {
        u[i + j * gridSizeX] = uLocal[threadIdx.y][threadIdx.x];
    }
}
