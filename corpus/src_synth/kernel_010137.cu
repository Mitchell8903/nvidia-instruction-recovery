// task: Update a running mean and variance (double) of P&L values for a block of paths.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pl_values, double* means, double* variances, int num_paths_per_block) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    extern __shared__ double shared_means[];
    extern __shared__ double shared_variances[];

    // Initialize shared memory
    if (tid < num_paths_per_block) {
        shared_means[tid] = 0.0;
        shared_variances[tid] = 0.0;
    }
    __syncthreads();

    double local_mean = 0.0;
    double local_variance = 0.0;

    // Compute mean and variance for the current block of paths
    for (int i = tid; i < num_paths_per_block; i += blockDim.x) {
        double pl_value = pl_values[bid * num_paths_per_block + i];
        local_mean += pl_value;
        local_variance += pl_value * pl_value;
    }
    __syncthreads();

    // Reduce means and variances to shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            local_mean += shared_means[tid + s];
            local_variance += shared_variances[tid + s];
        }
        __syncthreads();
    }

    // Write the results to global memory
    if (tid == 0) {
        means[bid] = local_mean;
        variances[bid] = local_variance;
    }
}
