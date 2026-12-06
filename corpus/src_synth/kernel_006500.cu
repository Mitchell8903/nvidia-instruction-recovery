// task: Apply reflecting boundary conditions to particles (float3).
// injection_type: waw_data_race

// args:   particles: input/output array of float3 positions, n_particles: number of particles
// bounds: n_particles > 0
// launch: (n_particles + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float3* particles, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    float3& particle = particles[idx];
    // Reflecting boundary conditions
    particle.x = fmod(particle.x, 2.0f);
    if (particle.x < 0.0f) particle.x += 2.0f;
    if (particle.x > 1.0f) particle.x -= 2.0f;

    particle.y = fmod(particle.y, 2.0f);
    if (particle.y < 0.0f) particle.y += 2.0f;
    if (particle.y > 1.0f) particle.y -= 2.0f;

    // Injecting WAW data race
    particle.z = fmod(particle.z, 2.0f);  // Removed atomic operation
    if (particle.z < 0.0f) particle.z += 2.0f;
    if (particle.z > 1.0f) particle.z -= 2.0f;
}
