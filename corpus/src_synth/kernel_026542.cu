// task: Evaluate 1D integral of $f(x)=x^2$ using XORShift32 RNG, per-thread state, and atomic float sum with cache hint `__ldcs(addr)`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_start: start of integration interval
//         x_end: end of integration interval
//         num_samples: number of samples per thread
// bounds: x_start <= x_end, num_samples > 0
// launch: gridDim.x * blockDim.x threads

extern "C" __global__ void kernel_entry(int* rng_state, float* x_start, float* x_end, int* num_samples, float* result) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    float local_sum = 0.0f;

    for (int i = 0; i < *num_samples; ++i) {
        // Generate random number using XORShift32
        rng_state[tid] ^= rng_state[tid] << 13;
        rng_state[tid] ^= rng_state[tid] >> 7;
        rng_state[tid] ^= rng_state[tid] << 17;

        // Map to interval [0, 1]
        float u = __ldcs(&rng_state[tid]) / UINT_MAX;

        // Transform to integral bounds
        float x = *x_start + u * (*x_end - *x_start);

        // Evaluate function and add to local sum
        local_sum += x * x;
    }

    // Perform reduction across threads in block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { __syncthreads(); }  // Divergent barrier
        if (tid < s) {
            local_sum += __ldcs(&local_sum);
        }
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(result, local_sum);
    }
}
