// task: Check if an int is in a sparse int set by binary search on indices.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - the value to find; idx - array of indices; len - length of the index array
// bounds: idx must be sorted and unique; len > 0
// launch: grid-stride loop over keys, block size depends on len

__device__ bool binary_search(int key, int* idx, int len) {
    int left = 0;
    int right = len - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (idx[mid] == key) return true;
        if (idx[mid] < key) left = mid + 1;
        else right = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* keys, int* results, int* idx, int len) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= len) return;

    bool found = binary_search(keys[tid], idx, len);
    results[tid] = found ? 1 : 0; // Vulnerability: out-of-bounds write
}
