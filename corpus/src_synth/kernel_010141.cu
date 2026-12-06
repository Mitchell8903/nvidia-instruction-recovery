// task: Aggregate portfolio value (double) by summing individual asset values, using __ballot_sync for active threads.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   assets_values: double array of individual asset values to aggregate
// bounds: assets_values is allocated with at least N elements where N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be equal to or greater than the number of assets

__device__ double sum_asset(double value, int tid) {
    __shared__ double shared_sum[32];
    if (tid < 32) {
        shared_sum[tid] = 0.0;
    }
    // Removed the following syncthreads() to introduce a race
    // __syncthreads();

    shared_sum[tid] += value;

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    double result;
    if (tid == 0) {
        result = shared_sum[0];
    } else {
        result = 0.0;
    }
    return result;
}

extern "C" __global__ void kernel_entry(double* assets_values, int num_assets) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x;

    if (bid + tid < num_assets) {
        double value = assets_values[bid + tid];
        double sum = sum_asset(value, tid);
        atomicAdd(assets_values + bid + tid, sum - value);
    }
}
