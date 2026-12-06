// task: Search `int` array for first occurrence of a specific bit pattern
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data (input int array), target (int to search for), result (output pointer to index)
// bounds: none, data size is determined by launch config
// launch: grid stride loop, block size must be 1 or greater

__device__ bool matchesPattern(int x, int pattern) {
    return (x & pattern) == pattern;
}

extern "C" __global__ void kernel_entry(const int* data, int target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    while (idx < gridDim.x * blockDim.x * 4096) { // Arbitrary upper bound
        if (matchesPattern(data[idx], target)) {
            *result = idx; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
            return;
        }
        idx += stride;
    }

    *result = -1; // Not found
}
