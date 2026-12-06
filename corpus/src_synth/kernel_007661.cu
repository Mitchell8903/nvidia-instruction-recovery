// task: Compute density for particles within a specified region of interest (float)
// injection_type: war_data_race

// args:   particles: pointer to particle positions, num_particles: number of particles, region_center: center of the region, region_radius: radius of the region, density: output array for densities
// bounds: num_particles > 0, region_radius >= 0
// launch: grid_size * block_size >= num_particles

extern "C" __global__ void kernel_entry(float* particles, int num_particles, float region_center, float region_radius, float* density) {
    long long particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx < num_particles) {
        float distance_squared = 0.0f;
        for (int i = 0; i < 3; ++i) {
            float diff = particles[particle_idx * 3 + i] - region_center;
            distance_squared += diff * diff;
        }
        if (distance_squared <= region_radius * region_radius) {
            atomicAdd(density, 1.0f); // Removed __syncthreads() here
        }
    }
}
