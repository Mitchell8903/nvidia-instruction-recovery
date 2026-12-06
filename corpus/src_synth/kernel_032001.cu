// task: Calculate the average number of vehicles per lane (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   num_vehicles: int - Total number of vehicles
// bounds: num_vehicles >= 0
// launch: blockDim.x * gridDim.x should be at least num_vehicles

__device__ float calculate_average(int* vehicles_per_lane, int num_lanes) {
    float sum = 0.0f;
    for (int i = 0; i <= num_lanes; ++i) { // Out-of-bounds read here
        sum += vehicles_per_lane[i];
    }
    return sum / num_lanes;
}

extern "C" __global__ void kernel_entry(int* devices_vehicles, int num_devices, float* avg_output) {
    extern __shared__ float shared_avg[];
    
    if (threadIdx.x >= num_devices) return;

    float avg_per_device = calculate_average(devices_vehicles + blockIdx.x * blockDim.x, blockDim.x);
    shared_avg[threadIdx.x] = avg_per_device;
    __syncthreads();

    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (threadIdx.x < stride) {
            shared_avg[threadIdx.x] += shared_avg[threadIdx.x + stride];
        }
        __syncthreads();
        stride /= 2;
    }

    if (threadIdx.x == 0) {
        avg_output[blockIdx.x] = shared_avg[0];
    }
}
