// task: Linear search `float` array for first occurrence using texture memory (read-only cache)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   array: float pointer to input array, value: float value to search for, result: int pointer to store index or -1 if not found
// bounds: array must be allocated and populated with valid floats, value is a single float, result must point to a valid int on host
// launch: grid-stride loop, linear search

extern "C" __global__ void kernel_entry(float* array, float value, int* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long n = gridDim.x * blockDim.x;

    for (long long i = idx; i <= n; i += blockDim.x * gridDim.x) { // Change < to <=
        if (array[i] == value) {
            atomicExch(result, i);
            __syncthreads();
            break;
        }
    }

    // Ensure result is initialized on all threads
    if (idx == 0) {
        if (*result == -1) *result = idx; // If no match was found, set to -1
    }
}
