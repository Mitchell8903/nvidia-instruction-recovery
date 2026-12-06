// task: Sample `int32_t` from a standard normal distribution (Box-Muller, per thread)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float box_muller(float u1, float u2) {
    float r = sqrtf(-2.0f * logf(u1));
    float theta = 2.0f * M_PI * u2;
    return r * cosf(theta);
}

extern "C" __global__ void kernel_entry(int32_t *out, float *rng_state) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    // Sample two uniform random numbers
    float u1 = rng_state[2 * idx];
    float u2 = rng_state[2 * idx + 1];

    if (threadIdx.x % 2 == 0) { // Introduce divergence at the barrier
        __syncthreads();
    }

    // Convert to standard normal distribution using Box-Muller transform
    float z0 = box_muller(u1, u2);
    out[idx] = static_cast<int32_t>(z0 * 1.732f); // Scale factor for approximately standard deviation of 1
}
