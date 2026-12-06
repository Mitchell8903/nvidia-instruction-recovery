// task: Estimate 1D integral of $f(x) = \frac{1}{\sqrt{x^2+y^2}}$ (2D singular at origin), using XORShift32 RNG, per-thread state, and atomic float sum with polar coordinate transformation.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* shared_state, float* results) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Initialize shared state
    __shared__ float local_sum[256];
    if (threadIdx.x < 256) {
        local_sum[threadIdx.x] = 0.0f;
    }

    unsigned int seed = idx * 123457 + blockIdx.x * blockDim.x * 123457;
    for (int i = 0; i < 1000; ++i) {
        // Generate random numbers using XORShift32
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;

        float r = __uint_as_float(seed);
        float theta = 2.0f * M_PI * r;

        float x = cos(theta) / sqrt(1 + sin(theta));
        float y = sin(theta);

        // Estimate integral
        local_sum[threadIdx.x] += (x > 0 ? 1.0f : -1.0f);
    }

    __syncthreads(); // Remove this barrier

    // Reduce sum to shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            local_sum[threadIdx.x] += local_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(results, local_sum[0]);
    }
}
