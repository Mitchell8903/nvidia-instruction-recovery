// task: Estimate 1D integral of $f(x)$ and its variance using XORShift32 RNG, per-thread state, producing sum and sum-of-squares with shared memory reduction, and outputting to device-managed memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f - pointer to function values, n - number of elements
// bounds: n > 0
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(float* f, int n, float* sum, float* variance) {
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < n) {
        s_data[tid] = f[gid];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    // Shared memory reduction for sum and sum-of-squares
    float local_sum = 0.0f, local_sum_sq = 0.0f;
    for (int i = tid; i < n / blockDim.x; i += blockDim.x) {
        local_sum += s_data[i];
        local_sum_sq += s_data[i] * s_data[i];
    }

    // Reduction on the host
    float block_sum = 0.0f, block_sum_sq = 0.0f;
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            local_sum += s_data[tid + stride];
            local_sum_sq += s_data[tid + stride] * s_data[tid + stride];
        }
        __syncthreads();
    }

    // Write results to global memory
    if (tid == 0) {
        atomicAdd(sum, block_sum);
        atomicAdd(variance, block_sum_sq - block_sum * block_sum / n);
    }
}
