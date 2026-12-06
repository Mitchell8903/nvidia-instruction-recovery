// task: Linear search `long long` array for first occurrence
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input array to search
//         value - value to search for
// bounds: arr is a valid pointer, len is non-negative
// launch: grid-stride loop over array elements

__device__ int linear_search(const long long* arr, long long value, size_t len) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid >= len) return -1; // Bounds check
    
    if (arr[gid] == value) {
        return gid; // Removed __syncthreads()
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const long long* arr, long long value, size_t len, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len) return; // Bounds check
    
    result[idx] = linear_search(&arr[idx], value, len - idx);
}
