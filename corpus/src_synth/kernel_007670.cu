// task: Compute density for particles and filter those with density below threshold (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: float* - input array of particle positions
//        densities: float* - output array of computed densities
//        num_particles: int - number of particles in the system
// bounds: num_particles > 0, particles and densities are valid pointers
// launch: grid-stride loop, single block, threads=num_particles

__device__ float distance2D(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(const float* particles, float* densities, int num_particles, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles) {
        float density = 0.0f;
        for (int j = 0; j < num_particles; ++j) {
            if (j != idx) {
                density += 1.0f / distance2D(particles[idx * 2], particles[idx * 2 + 1], particles[j * 2], particles[j * 2 + 1]);
            }
        }

        densities[idx] = density; // Move the write before the read

        if (density < threshold) {
            densities[idx] = -1.0f; // Filter out low-density particles
        }
    }
}
