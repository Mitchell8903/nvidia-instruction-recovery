// task: Calculate global `float` mean ocean current speed.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_mean(float *data, int length) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < length; i += blockDim.x) {
        sum += data[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *ocean_current_speeds, int num_points, float *mean_speed) {
    __shared__ float shared_data[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    float partial_sum = calculate_mean(ocean_current_speeds + idx, min(num_points - idx, blockDim.x));

    // WAW data race injection: remove the if (threadIdx.x < 256) guard
    shared_data[threadIdx.x] = partial_sum;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        mean_speed[blockIdx.x] = shared_data[0];
    }
}
