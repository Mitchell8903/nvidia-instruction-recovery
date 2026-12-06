// task: Interpolate PME forces from grid to particles using B-splines (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* forces - output force array, float* grid - input grid values, int nParticles - number of particles, int gridSize - size of the grid
// bounds: nParticles <= 1024, gridSize is a power of two
// launch: grid dim (gridSize), block dim (nParticles / blockDim.x)

__device__ float bSpline(float x) {
    if (x < 0.0f || x >= 1.0f) return 0.0f;
    if (x < 0.5f) return 2.0f * x * x * x;
    return -2.0f * x * x * x + 6.0f * x * x - 4.0f * x + 1.0f;
}

extern "C" __global__ void kernel_entry(float* forces, const float* grid, int nParticles, int gridSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nParticles) return;

    float x = forces[idx]; // Particle position in [0, gridSize)
    int i = static_cast<int>(x); // Integer part of x
    float t = x - i; // Fractional part of x

    float fx = 0.0f;
    for (int j = -2; j <= 2; ++j) {
        int k = i + j;
        if (k >= 0 && k < gridSize) {
            fx += bSpline(t - j) * grid[k];
        }
    }

    // Remove the __syncthreads() to introduce the WAR race
    forces[idx] = fx; // Store the interpolated force
}
