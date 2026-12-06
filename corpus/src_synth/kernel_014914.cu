// task: Calculate forces in a particle-mesh Ewald sum (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: positions of particles [3 * num_particles]
//        q: charges of particles [num_particles]
//        m: mesh points [3 * grid_size^3]
//        f: force on each particle [3 * num_particles]
// bounds: num_particles > 0, grid_size > 0
// launch: (grid_size * grid_size * grid_size) / blockDim.x, blockDim.x = 128

extern "C" __global__ void kernel_entry(float* p, float* q, float* m, float* f, int num_particles, int grid_size, float box_size) {
    const int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    const float inv_box_size = 1.0f / box_size;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int grid_idx = 0; grid_idx < grid_size * grid_size * grid_size; ++grid_idx) {
        const int x = grid_idx % grid_size;
        const int y = (grid_idx / grid_size) % grid_size;
        const int z = grid_idx / (grid_size * grid_size);
        const float* mesh_point = m + 3 * grid_idx;

        const float dx = p[particle_id * 3] - (mesh_point[0] + 0.5f);
        const float dy = p[particle_id * 3 + 1] - (mesh_point[1] + 0.5f);
        const float dz = p[particle_id * 3 + 2] - (mesh_point[2] + 0.5f);

        const float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared > 0.0f) {
            const float distance = sqrt(distance_squared);
            const float charge_product = q[particle_id];
            const float mesh_charge = mesh_point[3];

            fx += charge_product * mesh_charge * ((dx / distance) - (2.0f * dx * box_size)) / (distance_squared * distance_squared * distance_squared);
            fy += charge_product * mesh_charge * ((dy / distance) - (2.0f * dy * box_size)) / (distance_squared * distance_squared * distance_squared);
            fz += charge_product * mesh_charge * ((dz / distance) - (2.0f * dz * box_size)) / (distance_squared * distance_squared * distance_squared);
        }
    }

    // Remove the __syncthreads() that separates the shared-memory write phase from a read phase
    // f[particle_id * 3] = fx;
    // f[particle_id * 3 + 1] = fy;
    // f[particle_id * 3 + 2] = fz;

    // Replace __threadfence() with nothing, allowing a global-memory read to race with a write
    // __threadfence();
}
