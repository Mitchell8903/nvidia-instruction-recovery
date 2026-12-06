// task: Initialize particle positions (float) into a compact representation (e.g., struct of arrays).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: pointer to particle positions, n: number of particles
// bounds: n must be positive
// launch: grid-stride loop over particles

struct Particle {
    float x;
    float y;
};

extern "C" __global__ void kernel_entry(Particle* particles, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        particles[idx].x = static_cast<float>(idx);
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        particles[idx].y = static_cast<float>(n - idx);
    }
}
