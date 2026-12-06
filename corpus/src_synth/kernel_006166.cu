// task: Update spring forces on particles in a mass-spring system (float, atomic adds for force accumulation)
// injection_type: raw_data_race

// args:   float *positions - particle positions, int *connections - adjacency list, float *stiffness - stiffness values, float *forces - output forces, int n_particles - number of particles, int n_connections - number of connections, float dt - time step
// bounds: 0 <= i < n_particles, 0 <= j < n_connections, 0 <= connections[j] < n_particles
// launch: block size (128), grid size (n_particles + 127) / 128

extern "C" __global__ void kernel_entry(float *positions, int *connections, float *stiffness, float *forces, int n_particles, int n_connections, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_particles) return;

    forces[i] = 0.0f; // Initialize force to zero
    // __syncthreads(); // Removed the synchronization barrier

    for (int j = 0; j < n_connections; ++j) {
        const int neighbor = connections[j];
        const float dx = positions[neighbor] - positions[i];
        const float distance = fmaxf(fabsf(dx), 1e-6f); // Avoid division by zero
        const float force_mag = stiffness[j] * (distance - 1.0f) / distance; // Hooke's law
        forces[i] += dx * force_mag;
    }

    __syncthreads(); // Added the synchronization barrier here
}
