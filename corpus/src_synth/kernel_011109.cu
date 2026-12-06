// task: Hash join probe phase for int64 keys, outputting join results to global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   key1 - input keys to be probed, [0, n-1]
//        key2 - hash table keys, sorted and de-duplicated, [0, m-1]
//        out  - output buffer for join results, [0, n]
// bounds: n <= 1024*1024
// launch: (n + 1023) / 1024, 1024

__device__ int64_t binary_search(int64_t key, const int64_t* keys, int m) {
    int left = 0;
    int right = m - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (keys[mid] < key) {
            left = mid + 1;
        } else if (keys[mid] > key) {
            right = mid - 1;
        } else {
            return mid;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int64_t* key1, const int64_t* key2, int64_t* out, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int result = binary_search(key1[idx], key2, m);
        out[idx] = result == -1 ? -1 : key2[result];
    }
}
