// task: Compute SPH density for `float` particles using `shared memory` for neighbor data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (particle positions), vel (particle velocities), mass (particle masses), h (spline radius), density (output densities)
// bounds: pos, vel, mass, h arrays are well-aligned and non-empty; density array is correctly sized to match input particles
// launch: grid-stride loop over all particles

__device__ float kernel_spline(float r, float h) {
    if (r > h) return 0.0f;
    float u = r / h;
    return (1.0f - u) * (1.0f - u) * (2.0f - u);
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* mass, float h, float* density, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float total_density = 0.0f;
    __shared__ float shared_positions[256];
    shared_positions[threadIdx.x] = pos[idx];
    __syncthreads();

    for (int i = 0; i <= blockDim.x; ++i) { // Injected oob_read vulnerability
        float dx = shared_positions[i] - pos[idx];
        total_density += mass[idx] * kernel_spline(fabsf(dx), h);
    }

    density[idx] = total_density;
}
