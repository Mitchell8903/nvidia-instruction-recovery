// task: General: Compute element-wise minimum of two float arrays
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr1 (input array 1), arr2 (input array 2), result (output array)
// bounds: arr1 and arr2 have the same size, at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x >= size of arrays

extern "C" __global__ void kernel_entry(float* arr1, float* arr2, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float min_val = fminf(arr1[idx], arr2[idx]); // Move read to before write
        result[idx] = min_val; // Swap order of read and write
    }
}
