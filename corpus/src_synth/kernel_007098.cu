// task: Calculate the local density around each particle (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: double* - input array of particle positions
//         densities: double* - output array to store densities
//         num_particles: int - number of particles
// bounds: num_particles > 0, particles and densities are valid pointers
// launch: gridDim.x * blockDim.x >= num_particles

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(double* particles, double* densities, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    double density = 0.0;
    for (int i = 0; i < num_particles; ++i) {
        double dx = particles[4 * i] - particles[4 * idx];
        double dy = particles[4 * i + 1] - particles[4 * idx + 1];
        double dz = particles[4 * i + 2] - particles[4 * idx + 2];
        double dist = distance(dx, dy, dz, 0.0, 0.0, 0.0);
        if (dist > 0) {
            density += 1.0 / dist;
        }
    }

    densities[idx] = density;

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
