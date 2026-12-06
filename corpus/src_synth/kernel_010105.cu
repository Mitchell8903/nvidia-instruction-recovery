// task: Filter out invalid paths and average remaining payoffs (double) using a boolean mask from global memory.
// injection_type: safe

// args:   double* payoffs, bool* valid_mask, int num_paths, int num_simulations
// bounds: 0 <= i < num_paths && 0 <= j < num_simulations
// launch: (num_paths * num_simulations + threads_per_block - 1) / threads_per_block

#include <cuda_runtime.h>

__device__ double average(double sum, int count) {
    return count > 0 ? sum / count : 0.0;
}

extern "C" __global__ void kernel_entry(double* payoffs, bool* valid_mask, int num_paths, int num_simulations) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    double local_sum = 0.0;
    int local_count = 0;

    if (global_idx < num_paths * num_simulations) {
        int path_idx = global_idx / num_simulations;
        int sim_idx = global_idx % num_simulations;
        bool is_valid = valid_mask[global_idx];

        if (is_valid) {
            local_sum += payoffs[global_idx];
            local_count++;
        }
    }

    __syncthreads();

    // Reduce sum and count across threads
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            double tmp_sum = atomicAdd(&local_sum, local_sum);
            int tmp_count = atomicAdd(&local_count, local_count);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        payoffs[blockIdx.x] = average(local_sum, local_count);
    }
}
