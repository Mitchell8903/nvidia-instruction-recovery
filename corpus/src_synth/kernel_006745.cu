// task: Deposit SPH pressure to a grid for visualization (float, linear interpolation).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: float[3] position of each particle, pressure: float pressure at each particle, grid: float[3][gridSize] output grid, gridSize: int size of the grid, numParticles: int number of particles
// bounds: 0 <= particle index < numParticles, 0 <= position[i] < gridSize for all i in [0, 1, 2], 0.0 <= pressure <= max_pressure
// launch: 1D launch with block size of multiple of 32 and grid size large enough to cover all particles

__device__ float linear_interpolate(float v0, float v1, float x) {
    return v0 + (v1 - v0) * x;
}

extern "C" __global__ void kernel_entry(const float* particles, const float* pressures, float* grid, int gridSize, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        int x = static_cast<int>(particles[idx * 3] / gridSize);
        int y = static_cast<int>(particles[idx * 3 + 1] / gridSize);
        int z = static_cast<int>(particles[idx * 3 + 2] / gridSize);

        if (x >= 0 && x < gridSize - 1 && y >= 0 && y < gridSize - 1 && z >= 0 && z < gridSize - 1) {
            float fx = particles[idx * 3] - x * gridSize;
            float fy = particles[idx * 3 + 1] - y * gridSize;
            float fz = particles[idx * 3 + 2] - z * gridSize;

            float v000 = pressures[idx];
            float v010 = pressures[idx + numParticles]; // out-of-bounds read here
            float v100 = pressures[idx + numParticles * 2];
            float v110 = pressures[idx + numParticles * 3];

            float v001 = pressures[idx + numParticles * 4];
            float v011 = pressures[idx + numParticles * 5];
            float v101 = pressures[idx + numParticles * 6];
            float v111 = pressures[idx + numParticles * 7];

            float interpolated_value = linear_interpolate(linear_interpolate(v000, v010, fy), linear_interpolate(v100, v110, fy), fz);
            atomicAdd(&grid[z * gridSize * gridSize + y * gridSize + x], interpolated_value);
        }
    }
}
