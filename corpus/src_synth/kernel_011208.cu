// task: Grouped sum of int32 column after applying a filter (fused operation).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array of integers, n: size of the input array, threshold: filter threshold, result: output array for grouped sums
// bounds: n > 0, threshold is an integer
// launch: gridDim.x * blockDim.x >= n

__device__ int apply_filter(int value, int threshold) {
    return value > threshold ? value : 0;
}

extern "C" __global__ void kernel_entry(const int* data, int n, int threshold, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int filtered_value = apply_filter(data[idx], threshold);
    __shared__ int shared_sum[256];
    int lane_id = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;
    int total_sum = 0;

    for (int i = lane_id; i < filtered_value; i += warpSize) {
        total_sum += filtered_value;
    }

    // Remove __syncthreads() here
    for (int s = 16; s > 0; s >>= 1) {
        if (lane_id < s) {
            total_sum += __shfl_down_sync(0xFFFFFFFF, total_sum, s);
        }
        __syncthreads(); // Added back to maintain the original synchronization
    }

    if (lane_id == 0) {
        shared_sum[warp_id] = total_sum;
    }

    __syncthreads();

    if (warp_id == 0 && threadIdx.x < blockDim.x) {
        atomicAdd(result + blockIdx.x, shared_sum[threadIdx.x]);
    }
}
