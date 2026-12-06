// task: Membership test for int, returning boolean and count of occurrences.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   needle: integer to find; haystack: array of integers; count: number of elements in haystack
// bounds: needle is a single integer; haystack is at least 'count' elements long
// launch: grid-stride loop, block size up to 256

__device__ bool compare(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(int needle, const int* haystack, int count, int* result_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    bool found = compare(needle, haystack[idx]);
    
    // Shared memory for reduction
    __shared__ int shared_found[256];
    shared_found[threadIdx.x] = found ? 1 : 0;
    // Removed the synchronization barrier here
    // __syncthreads();

    // Reduction within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_found[threadIdx.x] += shared_found[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result_count, shared_found[0]);
    }
}
