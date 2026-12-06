// task: Search `float` array for first element that is `2^N`
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool is_power_of_two(float value) {
    float log_value = log2f(value);
    return floorf(log_value) == log_value;
}

extern "C" __global__ void kernel_entry(float* array, int n, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float value = array[idx];
    if (is_power_of_two(value)) {
        *result = static_cast<int>(value);  // Non-atomic write
    }
}
