// task: Calculate mean and standard deviation of MC terminal prices (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, int n_prices, float* mean, float* stddev) {
    // args:   prices - array of MC terminal prices (float), n_prices - number of prices, mean - output mean, stddev - output standard deviation
    // bounds: 0 <= i < n_prices for valid price indices
    // launch: any grid/block size

    __shared__ float shared_prices[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockIdx.y;

    int idx = gid * blockDim.x + tid;
    if (idx < n_prices) {
        shared_prices[tid] = prices[idx];
    } else {
        shared_prices[tid] = 0.0f; // Padding with zero for out-of-bounds indices
    }
    __syncthreads();

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < 256; i += blockDim.x) {
        if (i < n_prices) {
            sum += shared_prices[i];
            sum2 += shared_prices[i] * shared_prices[i];
        }
    }
    __syncthreads();

    float block_sum = 0.0f, block_sum2 = 0.0f;
    #pragma unroll
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            block_sum += __shfl_sync(0xFFFFFFFF, sum + shared_prices[tid + s], s);
            block_sum2 += __shfl_sync(0xFFFFFFFF, sum2 + shared_prices[tid + s] * shared_prices[tid + s], s);
        }
    }

    if (tid == 0) {
        mean[gid] = block_sum / n_prices; // WAW race here
        stddev[gid] = sqrtf(block_sum2 / n_prices - mean[gid] * mean[gid]);
    }
}
