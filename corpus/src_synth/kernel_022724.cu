// task: Calculate new particle velocities (half) using a standard PSO formula with half-precision constants.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* particles, float* velocities, float* personal_best, float* global_best, float* weights, float inertia, float cognitive, float social, int num_particles, int dimensions) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id >= num_particles) return;

    __shared__ float shared_personal_best[16];
    __shared__ float shared_global_best[16];

    int index = particle_id * dimensions;
    for (int i = 0; i < dimensions; ++i) {
        // Load personal best and global best into shared memory
        if (threadIdx.x == i % blockDim.x) {
            shared_personal_best[i] = personal_best[index + i];
            shared_global_best[i] = global_best[index + i];
        }
        __syncthreads();

        // PSO update rules
        float local_diff = particles[index + i] - shared_personal_best[i];
        float global_diff = particles[index + i] - shared_global_best[i];

        // Inject WAW data race by removing the atomic write and causing two threads to write different values
        if (threadIdx.x == 0) {
            velocities[index + i] = weights[0] * velocities[index + i] +
                                    weights[1] * cognitive * local_diff +
                                    weights[2] * social * global_diff;
        } else {
            velocities[index + i] = weights[0] * velocities[index + i] +
                                    weights[1] * cognitive * local_diff +
                                    weights[2] * social * global_diff;
        }
    }
}
