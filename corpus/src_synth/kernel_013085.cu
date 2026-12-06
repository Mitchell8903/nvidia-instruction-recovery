// task: Vector element-wise division with shared memory cache for dividend
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dividend (input array), divisor (input array), result (output array)
// bounds: both input arrays have at least size elements, where size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x should be equal to the size of the input and output arrays

__device__ float safe_divide(float dividend, float divisor) {
    if (divisor == 0.0f) {
        return 0.0f; // Handle division by zero
    }
    return dividend / divisor;
}

extern "C" __global__ void kernel_entry(float* dividend, const float* divisor, float* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return; // Bounds check
    }

    // Shared memory cache for divisor
    __shared__ float s_divisor;
    s_divisor = divisor[idx];  // Removed the if (threadIdx.x == 0) guard

    result[idx] = safe_divide(dividend[idx], s_divisor);
}
