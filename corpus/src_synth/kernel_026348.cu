// task: Estimate 1D integral of $f(x) = \frac{1}{\sqrt{x}}$ (singular at 0), using XORShift32 RNG, per-thread state, and atomic float sum with domain transformation.
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned int xorshift32(unsigned int *state) {
    unsigned int x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *state = x;
}

__device__ float transform_domain(float u, float a, float b) {
    return u * (b - a) + a;
}

extern "C" __global__ void kernel_entry(int n, unsigned int seed, float *output) {
    extern __shared__ float shared_sum[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int state = seed + idx;
    float u = xorshift32(&state);
    float x = transform_domain(u, 1e-6f, 1.0f); // Avoid singularity at 0
    float f_x = 1.0f / sqrtf(x);

    __syncthreads();

    if (threadIdx.x == 0) {
        shared_sum[0] = 0.0f;
    }
    __syncthreads();

    atomicAdd(&shared_sum[0], f_x);
    __syncthreads();

    if (idx < blockDim.x) {
        output[blockIdx.x] = shared_sum[0] / n * (1.0f - 1e-6f); // Scale by domain width
    }
}
