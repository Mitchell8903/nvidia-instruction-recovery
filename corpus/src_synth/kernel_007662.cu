// task: Calculate density with a cutoff radius for neighbor search (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions:  pointer to float array of particle positions [x1, y1, z1, x2, y2, z2, ...]
// bounds: positions are in [-100, 100] for each axis and there is at least one particle
// launch: grid size and block size must be equal to the number of particles

extern "C" __global__ void kernel_entry(float* positions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float density = 0.0f;
    const float cutoff_radius = 1.0f;

    for (int i = 0; i < gridDim.x; ++i) {
        if (i == idx) continue;
        float dx = positions[3 * i] - positions[3 * idx];
        float dy = positions[3 * i + 1] - positions[3 * idx + 1];
        float dz = positions[3 * i + 2] - positions[3 * idx + 2];
        float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared <= cutoff_radius * cutoff_radius) {
            density += 1.0f;
        }
    }

    // Remove __syncthreads() to introduce a race
    // __syncthreads();

    positions[idx * 4 + 3] = density;
}
