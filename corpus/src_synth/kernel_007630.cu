// task: Build an inverted list (cell index to list of particle indices, int)
// injection_type: oob_write

// args:   dev_particles: pointer to an array of particles with integer ids, num_particles: number of particles in the list, dev_cell_indices: pointer to an array of cell indices for each particle
// bounds: num_particles is a non-negative integer, dev_particles and dev_cell_indices are valid pointers to arrays of length at least num_particles
// launch: grid size and block size do not affect the correctness of the kernel

extern "C" __global__ void kernel_entry(int* dev_particles, int num_particles, int* dev_cell_indices) {
    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= num_particles) return;

    int cell_index = dev_cell_indices[particle_idx];
    int particle_id = dev_particles[particle_idx];

    // Inverted list logic here
    dev_cell_indices[cell_index + 1] = particle_id;  // Out-of-bounds write
}
