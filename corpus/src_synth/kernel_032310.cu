// task: Estimate conveyor belt utilization (float, item count per time unit, reduction).
// injection_type: safe

#include <cuda_runtime.h>

// args:   items_per_time_unit[] - array of items per time unit
// bounds: items_per_time_unit is a valid pointer to an array of at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x should not exceed the size of items_per_time_unit

extern "C" __global__ void kernel_entry(float* items_per_time_unit, float* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = items_per_time_unit[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_data[0];
    }
}
