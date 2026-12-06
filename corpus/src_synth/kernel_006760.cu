// task: SPH density calculation with periodic boundary conditions (float, neighbors wrapped).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_pos: positions of particles (float4)
//         out_density: output density values (float)
//         cell_size: size of each cell for hashing (float)
//         num_particles: total number of particles (int)
// bounds: 0 <= i < num_particles
// launch: (num_particles, 1, 1)

__device__ float hash_grid(float x, float y, float z, float cell_size) {
    return floorf(x / cell_size) + floorf(y / cell_size) * (1.0f / cell_size) + floorf(z / cell_size) * (1.0f / cell_size * 1024.0f);
}

__device__ void add_to_density(float *out_density, int idx, float value) {
    out_density[idx] = value; // Changed atomicAdd to non-atomic write
}

extern "C" __global__ void kernel_entry(const float4 *in_pos, float *out_density, float cell_size, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    float4 pos = in_pos[idx];
    float h = 0.2f; // smoothing length

    float density = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        if (i == idx) continue;

        float dx = pos.x - in_pos[i].x;
        float dy = pos.y - in_pos[i].y;
        float dz = pos.z - in_pos[i].z;

        // Apply periodic boundary conditions
        if (dx > 0.5f * cell_size) dx -= cell_size;
        else if (dx < -0.5f * cell_size) dx += cell_size;
        if (dy > 0.5f * cell_size) dy -= cell_size;
        else if (dy < -0.5f * cell_size) dy += cell_size;
        if (dz > 0.5f * cell_size) dz -= cell_size;
        else if (dz < -0.5f * cell_size) dz += cell_size;

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= h * h) {
            density += (315.0f / (64.0f * M_PI * h * h * h)) * (h * h - r2) * (h * h - r2);
        }
    }

    add_to_density(out_density, idx, density); // Changed atomicAdd to non-atomic write
}
