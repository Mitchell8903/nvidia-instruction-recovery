// task: Compute neighbors for each particle using a uniform grid search (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: float* - array of particle positions (x, y, z)
// bounds: grid size is 1024x1024x1024, max particles per block is 512
// launch: blockIdx.x and blockIdx.y index the grid cell, threadIdx.x indexes within that cell

__device__ float distance3D(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float search_radius) {
    const long long grid_size = 1024;
    const long long cell_size = grid_size / blockDim.y;
    const long long global_id = blockIdx.x * blockDim.y + threadIdx.y;

    if (threadIdx.x >= num_particles) return;

    float x = particles[threadIdx.x * 3];
    float y = particles[threadIdx.x * 3 + 1];
    float z = particles[threadIdx.x * 3 + 2];

    for (long long gx = blockIdx.x - 1; gx <= blockIdx.x + 1; ++gx) {
        for (long long gy = blockIdx.y - 1; gy <= blockIdx.y + 1; ++gy) {
            for (long long gz = blockIdx.z - 1; gz <= blockIdx.z + 1; ++gz) {
                if (gx >= 0 && gx < grid_size && gy >= 0 && gy < grid_size && gz >= 0 && gz < grid_size) {
                    float cell_x = gx * cell_size + threadIdx.x % cell_size;
                    float cell_y = gy * cell_size + threadIdx.y % cell_size;
                    float cell_z = gz * cell_size + blockIdx.z * blockDim.z + threadIdx.z;

                    if (cell_x == x && cell_y == y && cell_z == z) continue;

                    float dx = cell_x - x;
                    float dy = cell_y - y;
                    float dz = cell_z - z;
                    float dist = sqrtf(dx * dx + dy * dy + dz * dz);

                    if (dist <= search_radius) {
                        // Handle neighbor (e.g., write to output array)
                        particles[threadIdx.x * 3] = x; // Introducing WAR
                    }
                }
            }
        }
    }
}
