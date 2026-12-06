// task: Find `int` mode value in an array using hash map for counts
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr (input array), n (number of elements)
// bounds: n > 0, arr is non-empty
// launch: grid-stride loop, block size <= 256

__device__ int find_mode(int* arr, int n) {
    __shared__ int counts[256];
    int tid = threadIdx.x;
    int mode = 0;
    int max_count = 0;

    // Initialize shared memory
    if (tid < 256) {
        counts[tid] = 0;
    }
    __syncthreads();

    // Count occurrences of each value in the array
    for (long long i = tid; i < n; i += blockDim.x * gridDim.x) {
        int val = arr[i];
        if (val >= 0 && val < 256) {
            atomicAdd(&counts[val], 1);
        }
    }
    __syncthreads();

    // Find the mode in shared memory
    for (int i = 0; i < 256; ++i) {
        if (counts[i] > max_count) {
            max_count = counts[i];
            mode = i;
        }
    }

    return mode;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int* result) {
    *result = find_mode(arr, n);
}
