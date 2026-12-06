// task: Calculate time mean speed for a specific link (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   speeds: pointer to device array of speeds (float)
// bounds: num_links > 0, link_index < num_links
// launch: gridDim.x = ceil(num_links / blockDim.x), blockDim.x > 1

__device__ float calculate_mean_speed(float* speeds, int num_links) {
    long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_links) return 0.0f;

    float sum = 0.0f;
    for (long long i = thread_id; i < num_links; i += blockDim.x * gridDim.x) {
        sum += speeds[i];
    }
    __syncthreads();

    // Injected WAW race here: remove if (threadIdx.x == 0)
    float mean = sum / num_links;
    return mean;
}

extern "C" __global__ void kernel_entry(float* speeds, int link_index, float* output, int num_links) {
    *output = calculate_mean_speed(speeds, num_links);
}
