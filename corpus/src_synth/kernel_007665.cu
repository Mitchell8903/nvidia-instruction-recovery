// task: Compute fluid density for a smoothed P-rho relation (WCSPH, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n_particles: number of particles
//         positions:   pointer to particle positions [3*n_particles] (float)
//         densities:   output array for densities [n_particles] (float)
//         h:           smoothing length (float)
// bounds: n_particles > 0, positions and densities are valid pointers
// launch: grid size should be at least ceil(n_particles/256), block size 256

__device__ float kernel(float r, float h) {
    const float h_inv = 1.0f / h;
    const float q = r * h_inv;
    if (q < 3.0f) {
        return (1.0f - q) * (1.0f - q) * (1.0f - q);
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(int n_particles, const float* positions, float* densities, float h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    float density = 0.0f;
    for (int j = 0; j < n_particles; ++j) {
        const float dx = positions[3 * j] - positions[3 * idx];
        const float dy = positions[3 * j + 1] - positions[3 * idx + 1];
        const float dz = positions[3 * j + 2] - positions[3 * idx + 2];
        const float r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r > 0.0f) {
            density += kernel(r, h);
        }
    }
    densities[idx + 1] = density; // OOB write
}
