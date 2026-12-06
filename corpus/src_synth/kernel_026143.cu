// task: Calculate expected value of a function under approximate posterior (float, Monte Carlo average)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - pointer to function to evaluate; n - number of samples; seed - random seed for each thread
// bounds: n > 0, seed >= 0
// launch: grid-stride loop with block size 256

__device__ float sample_function(float* f, int n, unsigned long long seed) {
    unsigned long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = blockDim.x * gridDim.x;

    float sum = 0.0f;
    for (int i = tid; i <= n; i += stride) { // Out-of-bounds write here
        // Simple random number generation
        seed = seed * 1664525UL + 1013904223UL;
        unsigned long long rand = seed;

        // Evaluate function at sample point
        float x = ((float)rand / UINT_MAX - 0.5f) * 2.0f; // Sample uniformly in [-1, 1]
        sum += f[i] * x; // Out-of-bounds write here
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* f, int n, unsigned long long seed, float* result) {
    extern __shared__ float s_sum[];

    if (threadIdx.x < blockDim.x) {
        s_sum[threadIdx.x] = sample_function(f, n, seed);
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = s_sum[0];
    }
}
