// task: Power system restoration path prioritization (minimize time, maximize load, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dev_data: pointer to device data array, float type, input
// bounds: gridDim.x * blockDim.x >= size of dev_data
// launch: one block per element in dev_data

__device__ float custom_function(float x) {
    // Example device function
    return x * x;
}

extern "C" __global__ void kernel_entry(float* dev_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return; // Bounds check

    // Example operation: apply custom_function to each element
    float temp = dev_data[idx];
    dev_data[idx] = custom_function(temp);
}
