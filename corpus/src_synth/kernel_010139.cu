// task: Compute average (double) and standard deviation of asset prices at a given time step.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* prices, int n_prices, double* avg_std) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_prices) return;

    double price = prices[idx];
    double local_avg = 0.0, local_sum_sq = 0.0;

    // Accumulate local sum and sum of squares
    for (int i = idx; i < n_prices; i += blockDim.x * gridDim.x) {
        local_avg += price;
        local_sum_sq += price * price;
    }

    // Broadcast to shared memory
    __shared__ double shared_avg[256];
    shared_avg[threadIdx.x] = local_avg;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_avg[threadIdx.x] += shared_avg[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Calculate global average
    double global_avg = shared_avg[0] / n_prices;

    __shared__ double shared_sum_sq[256];
    shared_sum_sq[threadIdx.x] = local_sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum_sq[threadIdx.x] += shared_sum_sq[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Calculate global sum of squares
    double global_sum_sq = shared_sum_sq[0];

    // Write results to output array
    avg_std[0] = global_avg; // Removed the conditional check
    avg_std[1] = sqrt(global_sum_sq / n_prices - global_avg * global_avg); // Removed the conditional check
}
