// task: Hash table (int key, int val) with read-write locks for bucket access in chaining
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys: input array of int keys
//         vals: input/output array of int values
//         lock: input array of locks, 0 means unlocked
//         hash_func: pointer to a function that computes the hash value for a key
//         num_keys: number of keys to process
// bounds: num_keys <= 1024 * 1024
// launch: gridDim.x * blockDim.x >= num_keys

extern "C" __global__ void kernel_entry(int* keys, int* vals, unsigned char* lock, int (*hash_func)(int), int num_keys) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    const int hash_val = hash_func(keys[idx]);
    const int bucket_idx = hash_val % 1024; // Assuming buckets are indexed from 0 to 1023

    __shared__ unsigned char shared_lock[1024];
    if (threadIdx.x == 0) {
        shared_lock[bucket_idx] = lock[bucket_idx];
    }
    __syncthreads();

    while (shared_lock[bucket_idx]) {
        __syncthreads();
    }

    // Read/write operations on the bucket
    vals[idx + 1] += 1; // Example operation: increment value

    if (threadIdx.x == 0) {
        lock[bucket_idx] = 1;
        shared_lock[bucket_idx] = 1;
    }
    __syncthreads();
}
