// task: Reorder particles based on position within grid cells (int, cell index).
// injection_type: raw_data_race

// args:   particles: pointer to array of particle positions (int), cell_indices: pointer to array of cell indices (int)
// bounds: particles and cell_indices are valid for 0 <= i < num_particles
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(int* particles, int* cell_indices, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        int particle = particles[idx];
        int cell_index = cell_indices[idx];

        // Reorder particles based on position within grid cells
        int target_idx = cell_index * 1024 + particle; // Assuming a maximum of 1024 particles per cell for simplicity

        __syncthreads(); // Missing barrier to separate write and read phases

        if (target_idx < num_particles) {
            particles[target_idx] = particle;
        }
    }
}
