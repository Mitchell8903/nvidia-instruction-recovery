// task: Monte Carlo Integration for float 2D polynomial (x^2+y^2) with per-block partial sums to global memory using Sobol quasi-random sequences random numbers from texture memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* out, 
    float* sobol_seq, 
    int num_samples_per_block, 
    int block_idx) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long sample_offset = static_cast<long long>(idx) * num_samples_per_block;

    __shared__ float partial_sum[256];
    if (threadIdx.x < 256) {
        partial_sum[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_samples_per_block; i += blockDim.x) {
        const float x = sobol_seq[sample_offset + i * 2];
        const float y = sobol_seq[sample_offset + i * 2 + 1];
        sum += x * x + y * y;
    }

    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            partial_sum[threadIdx.x] += partial_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard
    out[block_idx] = partial_sum[0];  // Plain non-atomic write
}
