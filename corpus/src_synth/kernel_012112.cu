// task: Check membership for multiple queries against a single sorted `int` array.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* keys - the sorted array of integers
//         int* query - the array of query integers
//         int key_count - number of elements in the keys array
//         int query_count - number of elements in the query array
//         bool* result - output array indicating membership (true if member, false otherwise)
// bounds: keys is sorted; both arrays are non-empty
// launch: grid-stride loop with block size that fits into shared memory

extern "C" __global__ void kernel_entry(int* keys, int* query, int key_count, int query_count, bool* result) {
    const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (query_index >= query_count) {
        return;
    }
    
    __shared__ int shared_keys[256];
    int local_key_count = (key_count + 255) / 256;
    int shared_offset = blockIdx.x * 256;
    for (int i = threadIdx.x; i < local_key_count; ++i) {
        if (shared_offset + i < key_count) {
            shared_keys[i] = keys[shared_offset + i];
        } else {
            shared_keys[i] = INT_MAX; // Sentinel value
        }
    }
    
    __syncthreads();
    
    int left = 0;
    int right = local_key_count - 1;
    bool is_member = false;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (shared_keys[mid] == query[query_index]) {
            is_member = true;
            break;
        } else if (shared_keys[mid] < query[query_index]) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    
    result[query_index] = is_member;
}
