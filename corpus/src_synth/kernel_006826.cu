// task: Deposit SPH internal energy density to a grid (float, linear interpolation).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *grid, int width, int height, int depth, float *positions, float *masses, float *densities, float dt, float cs2, int num_particles
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth, 0 <= particle_index < num_particles
// launch: grid size (width, height, depth), block size (16, 16, 16)

extern "C" __global__ void kernel_entry(float *grid, int width, int height, int depth, float *positions, float *masses, float *densities, float dt, float cs2, int num_particles) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float grid_value = 0.0f;
    for (int particle_index = 0; particle_index < num_particles; ++particle_index) {
        int px = static_cast<int>(positions[particle_index * 3] + 0.5f);
        int py = static_cast<int>(positions[particle_index * 3 + 1] + 0.5f);
        int pz = static_cast<int>(positions[particle_index * 3 + 2] + 0.5f);

        if (px >= width || py >= height || pz >= depth) continue;

        float wx, wy, wz;
        if (x < px) wx = static_cast<float>(x - px); else wx = 1.0f - static_cast<float>(px - x);
        if (y < py) wy = static_cast<float>(y - py); else wy = 1.0f - static_cast<float>(py - y);
        if (z < pz) wz = static_cast<float>(z - pz); else wz = 1.0f - static_cast<float>(pz - z);

        float w = wx * wy * wz;
        grid_value += masses[particle_index] * densities[particle_index] * w / cs2 * dt;
    }

    atomicAdd(&grid[(z + 1) * width * height + y * width + x], grid_value); // OOB WRITE
}
