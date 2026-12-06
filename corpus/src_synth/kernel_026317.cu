// task: Compute 2D integral of $f(x,y)$ and its variance using PCG32 RNG, per-thread state, producing sum and sum-of-squares with warp-level reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float pcg32_random(float seed) {
    unsigned int state = __float_as_uint(seed);
    state *= 747796405u;
    state += 2891336453u;
    return __uint_as_float(state);
}

extern "C" __global__ void kernel_entry(int N, int M, float *f, float *result_sum, float *result_variance) {
    extern __shared__ float s_data[];

    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= N || y >= M) return;

    float value = f[y * N + x];

    // Per-thread sum and sum-of-squares
    __shared__ float s_sum[32];
    __shared__ float s_ss[32];

    unsigned int tid = threadIdx.x;
    unsigned int pid = threadIdx.y * blockDim.x + tid;

    s_data[pid] = value;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float temp_sum = s_data[pid + s];
            s_data[pid] += temp_sum;
            s_data[pid + s] = temp_sum; // OOB WRITE
        }
        __syncthreads();
    }

    s_sum[tid] = s_data[pid];
    s_ss[tid] = value * value;

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float temp_ss = s_data[pid + s] * s_data[pid + s];
            s_data[pid] += temp_ss;
            s_data[pid + s] = temp_ss; // OOB WRITE
        }
        __syncthreads();
    }

    s_ss[tid] = s_data[pid];

    if (tid == 0) {
        float warp_sum = s_sum[0];
        float warp_ss = s_ss[0];

        for (unsigned int i = 1; i < blockDim.x; ++i) {
            warp_sum += s_sum[i];
            warp_ss += s_ss[i];
        }

        __syncthreads();

        if (tid == 0) {
            atomicAdd(result_sum, warp_sum);
            atomicAdd(result_variance, warp_ss);
        }
    }
}
