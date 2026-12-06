// task: Update particle positions (float) by adding velocities, avoiding branch divergence.
// injection_type: oob_read

// args:   particles: float pointer to particle positions, velocities: float pointer to particle velocities, num_particles: int number of particles
// bounds: num_particles > 0
// launch: num_particles is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* particles, float* velocities, int num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_particles)) { // Introduce out-of-bounds READ by removing the check
        particles[idx] += velocities[idx];
    }
}
