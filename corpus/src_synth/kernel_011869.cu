// task: Hash table based prefix sum (int key, int val) where keys determine ordering (complex)
// injection_type: oob_read

// args:   keys - pointer to array of int keys, vals - pointer to array of int values, n - number of elements
// bounds: keys and vals must be at least n elements long, n > 0
// launch: grid size should be (n+255)/256 for blocks of up to 256 threads

#include <cuda_runtime.h>

__device__ int binary_search(int* keys, int key, int lo, int hi) {
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (keys[mid] == key)
            return mid;
        else if (keys[mid] < key)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1; // Key not found
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    // Perform binary search to find the prefix sum position
    int key = keys[idx];
    int pos = binary_search(keys, key, 0, idx); // Vulnerability: shifted read index by +1
    if (pos != -1) {
        vals[idx] += vals[pos];
    }
}
