// task: Range search `int` array for elements `[min_val, max_val]`, return all indices via stream compaction
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of integers, min_val - minimum value for range, max_val - maximum value for range
// bounds: A must be a valid pointer to at least 'size' elements; size must be greater than 0.
// launch: grid-stride loop with dynamic parallelism enabled

__device__ __forceinline__ bool is_in_range(int value, int min_val, int max_val) {
    return value >= min_val && value <= max_val;
}

extern "C" __global__ void kernel_entry(const int* A, int size, int min_val, int max_val, char* result_mask) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = tid; i < size; i += stride) {
        if (is_in_range(A[i], min_val, max_val)) {
            result_mask[i] = 1; // Removed atomicAdd
        } else {
            result_mask[i] = 0; // Removed atomicExch
        }
    }
}
