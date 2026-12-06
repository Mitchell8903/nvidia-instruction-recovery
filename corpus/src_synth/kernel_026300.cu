// task: Perform 1D integral of $f(x)=x^3$ using LCG RNG, multiple samples per thread, and Kahan summation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *out, int n, unsigned long seed, unsigned long increment, unsigned long multiplier
// bounds: out must be allocated with size at least n * sizeof(float)
// launch: grid-stride loop; each thread computes multiple samples using LCG and Kahan summation

extern "C" __global__ void kernel_entry(float *out, int n, unsigned long seed, unsigned long increment, unsigned long multiplier) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    float c = 0.0f;
    for (int i = 0; i < 1024; ++i) {
        unsigned long rand_val = seed;
        seed = (multiplier * rand_val + increment) & 0xFFFFFFFFFFFFFFFFULL;

        float x = (float)(rand_val % n) / (n - 1);
        float y = x * x * x;
        float t = sum + y; // Removed __syncthreads() here
        c = (t - sum) - y;
        sum = t;

        out[idx] = sum; // Moved write after the read that it depends on
    }
}
