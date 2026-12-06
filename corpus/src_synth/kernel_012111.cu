// task: Check if a `long long` element is in a sorted `long long` array using `__shfl_sync` for warp-level search.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   value_to_find - The value to search for in the array
//        sorted_array  - Pointer to the sorted array
//        size          - Number of elements in the array
// bounds: size > 0, sorted_array is properly sorted in ascending order
// launch: grid-stride loop over the array, assuming power-of-2 block sizes

__device__ int warp_binary_search(long long value_to_find, const long long* sorted_array, int size) {
    __shared__ long long shared_array[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx <= size) {  // Change this to introduce the out-of-bounds write
        shared_array[tid] = sorted_array[idx];
    } else {
        shared_array[tid] = INT_MAX;  // Ensure out-of-bounds accesses are invalid
    }
    __syncthreads();

    // Perform warp-level binary search
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s && value_to_find >= shared_array[tid]) {
            shared_array[tid] = shared_array[tid + s];
        }
        __syncthreads();
    }

    return shared_array[0] == value_to_find;
}

extern "C" __global__ void kernel_entry(long long value_to_find, const long long* sorted_array, int size) {
    bool result = warp_binary_search(value_to_find, sorted_array, size);
    // Output the result (assuming some form of atomic write or reduction for all results)
}
