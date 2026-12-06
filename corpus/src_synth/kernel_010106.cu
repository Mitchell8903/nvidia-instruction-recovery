// task: Compute the average time-weighted price (float) for a specific path.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prices[long long]: input array of prices, timestamps[long long]: input array of timestamps, weights[float]: input array of weights, count[int]: number of elements in arrays
// bounds: 0 <= index < count for all arrays
// launch: grid-stride loop over indices

__device__ float compute_weighted_average(float price, float timestamp, float weight) {
    return (price * timestamp * weight);
}

extern "C" __global__ void kernel_entry(float* prices, long long* timestamps, float* weights, float* result, int count) {
    const long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= static_cast<long long>(count)) return;

    float weighted_price = compute_weighted_average(prices[global_index], static_cast<float>(timestamps[global_index]), weights[global_index]);
    
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    // __syncthreads(); removed

    atomicAdd(&shared_sum, weighted_price);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum / static_cast<float>(count));
    }
}
