// task: Hash table (int key, int val) for mapping string pointers to integer IDs (pre-hashed strings)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   keys - input array of pre-hashed string keys
//         vals - output array of corresponding integer IDs
//         hash_table - pre-allocated hash table with key-value pairs
//         n_keys - number of keys to process
// bounds: 0 <= i < n_keys for all indices
// launch: block size must be a power of two and less than or equal to 128

__device__ __forceinline__ int get_hash_bucket(int key, int table_size) {
    return key % table_size;
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* hash_table, int n_keys, int table_size) {
    __shared__ int shared_table[128];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_keys) {
        int bucket = get_hash_bucket(keys[idx], table_size);

        // Load into shared memory
        if (threadIdx.x == 0) {
            shared_table[bucket] = vals[idx];
        }
        __syncthreads();

        // Write to global memory from shared memory
        hash_table[bucket] = shared_table[bucket]; // Removed the guard
    }

    __syncthreads();
}
