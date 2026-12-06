// task: Compute pressure force and filter contributions from non-fluid particles (float)
// injection_type: divergent_thread

// args:   d_pressureForce: output array for pressure force, d_nonFluidParticles: input array of non-fluid particles, d_fluidIndices: indices of fluid particles, numParticles: total number of particles
// bounds: 0 <= i < numParticles, 0 <= d_fluidIndices[j] < numParticles
// launch: grid-stride loop, full block occupancy

extern "C" __global__ void kernel_entry(float* d_pressureForce, const float* d_nonFluidParticles, const int* d_fluidIndices, int numParticles) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles) return;

    // Initialize pressure force for the current particle
    d_pressureForce[i] = 0.0f;

    // Iterate over all non-fluid particles to compute filter contributions
    for (int j = 0; j < numParticles; ++j) {
        // Skip if the particle is fluid
        if (d_fluidIndices[j] == i) continue;

        // Compute distance between current and non-fluid particle
        float dx = d_nonFluidParticles[j * 3 + 0] - d_nonFluidParticles[i * 3 + 0];
        float dy = d_nonFluidParticles[j * 3 + 1] - d_nonFluidParticles[i * 3 + 1];
        float dz = d_nonFluidParticles[j * 3 + 2] - d_nonFluidParticles[i * 3 + 2];
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);

        // Apply filter function
        if (distance > 0.0f) {
            float filterValue = exp(-distance); // Example filter function
            d_pressureForce[i] += filterValue;
        }
    }

    if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence
}
