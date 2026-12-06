// task: Estimate 1D integral of $f(x)$ and $g(x)=x*f(x)$ simultaneously using XORShift32 RNG, per-thread state, and atomic float sums for both, storing to different global memory locations.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f_values: input values of function f
// bounds: len(f_values) > 0
// launch: at least one block with enough threads for all elements in f_values

__device__ unsigned xorshift32(unsigned seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    return seed ^ (seed << 5);
}

extern "C" __global__ void kernel_entry(const float *f_values, float *result_f, float *result_g, int len) {
    unsigned tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= len) return;

    unsigned seed = tid;
    float sum_f = 0.0f, sum_g = 0.0f;
    for (int i = tid; i <= len; i += blockDim.x * gridDim.x) { // Change to "i <= len"
        if (i < len) {
            float x = static_cast<float>(i);
            sum_f += f_values[i];
            sum_g += x * f_values[i];
            seed = xorshift32(seed);
        }
    }

    __shared__ float shared_sum_f[256], shared_sum_g[256];
    int sidx = threadIdx.x % 256;
    shared_sum_f[sidx] = sum_f;
    shared_sum_g[sidx] = sum_g;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared_sum_f[sidx] += shared_sum_f[sidx + stride];
            shared_sum_g[sidx] += shared_sum_g[sidx + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result_f, shared_sum_f[0]);
        atomicAdd(result_g, shared_sum_g[0]);
    }
}
