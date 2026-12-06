// task: Build neighbor list for SPH particles using uniform grid (int)
// injection_type: divergent_thread

// args:   pos: particle positions, radius: particle interaction radius, grid_size: size of uniform grid, num_particles: number of particles
// bounds: pos is a 2D array where each entry is an int; radius, grid_size, and num_particles are int; pos[0] has range [0, grid_size-1], pos[1] has range [0, grid_size-1]
// launch: (num_particles + 255) / 256

extern "C" __global__ void kernel_entry(int* pos, float radius, int* grid_size, int* num_particles, int* neighbor_list, int* neighbor_count) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= *num_particles) return;

    int grid_x = pos[2 * particle_id];
    int grid_y = pos[2 * particle_id + 1];

    int start_x = max(0, grid_x - static_cast<int>(radius));
    int end_x = min(*grid_size - 1, grid_x + static_cast<int>(radius));
    int start_y = max(0, grid_y - static_cast<int>(radius));
    int end_y = min(*grid_size - 1, grid_y + static_cast<int>(radius));

    for (int j = start_y; j <= end_y; ++j) {
        for (int i = start_x; i <= end_x; ++i) {
            if ((i != grid_x || j != grid_y) && pos[2 * particle_id] == i && pos[2 * particle_id + 1] == j) {
                int neighbor_id = atomicAdd(neighbor_count, 1);
                if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
                neighbor_list[neighbor_id] = particle_id;
            }
        }
    }
}
