// task: Calculate variance of path lengths of all ants for monitoring (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ant_paths: input array of float representing path lengths of ants
// bounds: None
// launch: The total number of elements in ant_paths must be divisible by blockDim.x * gridDim.x
extern "C" __global__ void kernel_entry(const float* ant_paths, int num_ants, float* variance) {
    __shared__ float shared_var[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ants) {
        return;
    }

    float path_length = ant_paths[idx];
    // Removed __syncthreads()

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    // Warp reduce to calculate the sum of all path lengths
    for (int s = 16; s > 0; s >>= 1) {
        if (lane_id < s) {
            path_length += __shfl_down_sync(0xFFFFFFFF, path_length, s);
        }
    }

    if (lane_id == 0) {
        shared_var[warp_id] = path_length;
    }
    __syncthreads();

    // Block reduce to calculate the sum of all warp sums
    int block_sum = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) {
        if (threadIdx.x == i * 32) {
            block_sum += shared_var[i];
        }
    }

    __syncthreads();

    // Calculate variance
    float sum = 0;
    for (int i = blockIdx.x * blockDim.x; i < num_ants; i += blockDim.x * gridDim.x) {
        sum += ant_paths[i] - block_sum / num_ants;
    }
    __syncthreads();

    int threads_per_block = blockDim.x * gridDim.x;
    int stride = 256;
    while (stride < threads_per_block) {
        if (threadIdx.x < stride / 2) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, stride / 2);
        }
        stride *= 2;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        variance[0] = sum * sum / num_ants;
    }
}
