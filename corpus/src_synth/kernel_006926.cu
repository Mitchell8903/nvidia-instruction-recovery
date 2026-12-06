// task: Reduce per-particle potential energy to a single sum using block-level reduction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* particles - input array of particle positions and velocities
// bounds: 1 <= n_particles <= 1024 * blockDim.x
// launch: <<<n_blocks, threads_per_block>>> with grid-stride loop

__device__ float reduce(float a, float b) {
    return fminf(a, b);
}

extern "C" __global__ void kernel_entry(const float* particles, float* results, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    // Load particle position and velocity
    float pos = particles[idx];

    // Perform reduction within block
    __shared__ float s_data[256];
    s_data[threadIdx.x] = pos;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = reduce(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) __syncthreads();
    }

    // Write result for this block
    if (threadIdx.x == 0) {
        results[blockIdx.x] = s_data[0];
    }
}
