// task: Check for NaN values in float vector (returns boolean)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input float vector to check for NaNs, size: number of elements in the vector
// bounds: 0 <= size
// launch: any valid grid and block configuration

__device__ bool is_nan(float value) {
    return (value != value);
}

extern "C" __global__ void kernel_entry(float* data, int size, bool* result) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= size) {
        return;
    }

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    result[idx] = is_nan(data[idx]);
}
