// task: PIC charge deposition to grid (CIC, shared memory, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *grid - output grid, float *positions - particle positions, float *charges - particle charges, int *counts - counts of particles per thread block
// bounds: Positions and charges are within valid memory range. Grid size is known at compile time.
// launch: Each thread block processes a fixed number of particles.

#define GRID_SIZE 1024

__device__ __forceinline__ float interpolate(float x, float lower, float upper) {
    return lower + (upper - lower) * x;
}

extern "C" __global__ void kernel_entry(float *grid, const float *positions, const float *charges, int *counts) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numParticles = counts[bid];

    __shared__ float sharedGrid[GRID_SIZE + 2];

    // Initialize shared memory
    for (int i = tid; i < GRID_SIZE + 2; i += blockDim.x) {
        sharedGrid[i] = 0.0f;
    }
    __syncthreads();

    for (int p = tid; p < numParticles; p += blockDim.x) {
        int idx = positions[p * 3];
        float wx = interpolate(positions[p * 3 + 1], -0.5f, 0.5f);
        float wy = interpolate(positions[p * 3 + 2], -0.5f, 0.5f);

        int xlow = idx - 1;
        int ylow = idx - 1;

        float wxl = 1.0f - fabs(wx);
        float wyl = 1.0f - fabs(wy);

        for (int dx = 0; dx < 2; ++dx) {
            for (int dy = 0; dy < 2; ++dy) {
                int x = xlow + dx;
                int y = ylow + dy;

                if (x >= 0 && x <= GRID_SIZE) { // Change to x <= GRID_SIZE
                    sharedGrid[x] += charges[p] * wxl * wyl * ((dx == 0) ? wx : 1.0f - wx);
                }
            }
        }
    }

    __syncthreads();

    // Write to global grid
    for (int i = tid; i < GRID_SIZE + 2; i += blockDim.x) {
        atomicAdd(&grid[bid * (GRID_SIZE + 2) + i], sharedGrid[i]);
    }
}
