// task: Estimate 1D integral of $f(x)$ and $g(x)=x*f(x)$ simultaneously using XORShift32 RNG, per-thread state, and atomic float sums for both.
// injection_type: safe

// args:   n - number of points in the interval [0, 1], seed - initial seed for the RNG
// bounds: n > 0, seed is a valid unsigned int
// launch: grid size * block size must be at least n

#include <cuda_runtime.h>

__device__ float xorshift32(unsigned int &x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return (float)x / UINT_MAX;
}

extern "C" __global__ void kernel_entry(int n, unsigned int seed, float *f_values, float *g_values) {
    extern __shared__ float s_f_sum[];
    extern __shared__ float s_g_sum[];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int local_seed = seed ^ (blockIdx.x << 16u) ^ threadIdx.x;
    float f_val = xorshift32(local_seed);
    float g_val = idx * f_val;

    __syncthreads();

    s_f_sum[threadIdx.x] = f_val;
    s_g_sum[threadIdx.x] = g_val;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_f_sum[threadIdx.x] += s_f_sum[threadIdx.x + s];
            s_g_sum[threadIdx.x] += s_g_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(f_values, s_f_sum[0]);
        atomicAdd(g_values, s_g_sum[0]);
    }
}
