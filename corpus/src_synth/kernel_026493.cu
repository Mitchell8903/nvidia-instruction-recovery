// task: Compute 1D integral with multiple samples (2048) per thread, LCG RNG, per-thread state, and Kahan summation (float), avoiding shared memory bank conflicts for local state.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   base: float - lower bound of the integration interval
//         range: float - length of the integration interval
//         samples_per_thread: int - number of samples per thread (fixed at 2048)
// bounds: base >= 0.0, range > 0.0, samples_per_thread > 0
// launch: block size should be 1D with multiple blocks to cover the entire integration interval

extern "C" __global__ void kernel_entry(float* result, float base, float range, int samples_per_thread) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    float local_sum = 0.0f;
    float kahan_c = 0.0f;

    // LCG RNG: X_{n+1} = (a*X_n + c) % m
    const unsigned long long a = 1664525;
    const unsigned long long c = 1013904223;
    const unsigned long long m = 4294967296ULL;

    // Seed the LCG with a unique value based on thread ID and block ID
    unsigned long long seed = (gid * blockDim.x + tid) * samples_per_thread;

    for (int i = 0; i < samples_per_thread; ++i) {
        unsigned long long z = (a * seed + c) % m;
        float rand_val = __uint_as_float(z & 0x7fffffffu) / 2147483648.0f;

        // Compute the function value at the random point
        float x = base + range * rand_val;
        float f_x = sin(x) * cos(x);

        // Kahan summation to avoid floating-point error accumulation
        float y = f_x - kahan_c;
        float t = local_sum + y;
        kahan_c = (t - local_sum) - y;
        local_sum = t;
    }

    // Introduce barrier divergence by checking tid % 2 == 0
    if (tid % 2 == 0) {
        __syncthreads();
    }

    // Atomic add to the result array
    atomicAdd(result, local_sum);
}
