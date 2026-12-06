// task: Calculate leaf values for a regression tree (average, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data points (float), n: number of data points (int)
// bounds: n > 0
// launch: grid stride loop over all data points

__device__ float calculate_leaf_value(float* data, int idx) {
    return data[idx];
}

extern "C" __global__ void kernel_entry(float* leaf_values, float* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Injected WAW race: replace atomicAdd with a plain non-atomic write
        leaf_values[idx] = calculate_leaf_value(data, idx);
    }
}
