// task: Apply boundary conditions (float) to particles, varying per sub-swarm.
// injection_type: oob_write

// args:   float* particles - array of particle positions
// bounds: Each sub-swarm has a fixed boundary defined by min and max coordinates.
// launch: Each thread block processes one sub-swarm.

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float* swarm_min, float* swarm_max) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_particles) return;

    // Calculate global index
    long long global_idx = static_cast<long long>(blockIdx.y) * gridDim.y + blockIdx.z;
    
    // Bounds check for each sub-swarm
    float min_x, max_x, min_y, max_y, min_z, max_z;
    min_x = swarm_min[global_idx];
    max_x = swarm_max[global_idx];
    min_y = swarm_min[global_idx + num_particles];  // OOB write here: accessing out of bounds
    max_y = swarm_max[global_idx + num_particles];  // OOB write here: accessing out of bounds
    min_z = swarm_min[global_idx + 2 * num_particles];
    max_z = swarm_max[global_idx + 2 * num_particles];

    // Apply boundary conditions
    if (particles[idx] < min_x) particles[idx] = min_x;
    if (particles[idx] > max_x) particles[idx] = max_x;
}
