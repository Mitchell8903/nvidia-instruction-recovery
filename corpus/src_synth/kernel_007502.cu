// task: Compute particle density using Wendland C2 kernel (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: float array of particle positions, n_particles: int number of particles, radius: float kernel radius, h: float spacing between grid points
// bounds: n_particles > 0, radius > 0, h > 0
// launch: grid-stride loop over particles

__device__ float wendlandC2(float r, float h) {
    if (r < h) {
        return ((35. / 16.) * pow(1. - pow(r / h, 2), 4));
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* particles, int n_particles, float radius, float h, float* densities) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_particles) return;

    float density = 0.0f;
    for (long long j = 0; j < n_particles; ++j) {
        if (i == j) continue;
        float dx = particles[i] - particles[j];
        if (abs(dx) <= radius) {
            density += wendlandC2(abs(dx), h);
        }
    }

    densities[i] = density;

    // Inject barrier-divergence bug
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
