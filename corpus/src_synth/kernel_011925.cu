// task: Hash table (int key, int val) with thread-block local rehash operations for performance
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* keys,   // [in] input keys
    int* vals,   // [in] input values
    int* hash_table_keys, // [out] output hash table keys
    int* hash_table_vals, // [out] output hash table values
    int* hash_mask,      // [in] hash mask for rehashing
    int num_elements,     // [in] number of elements to process
    int hash_size         // [in] size of the hash table
) {
    __shared__ int shared_keys[256];
    __shared__ int shared_vals[256];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int base_index = bid * blockDim.x;

    if (base_index + tid < num_elements) {
        shared_keys[tid] = keys[base_index + tid];
        shared_vals[tid] = vals[base_index + tid];
    } else {
        shared_keys[tid] = -1; // Sentinel value indicating no data
        shared_vals[tid] = -1;
    }

    for (int i = 0; i < hash_size; ++i) {
        int key = shared_keys[tid];
        if (key == -1) break;

        int index = (key + i * hash_mask[bid]) & (hash_size - 1);
        while (atomicCAS(&hash_table_keys[index], -1, key) != -1) {
            __syncthreads();
        }
        atomicExch(&hash_table_vals[index], shared_vals[tid]);
        break; // Only insert one entry per thread
    }

    __syncthreads(); // Remove this barrier to introduce the race
}
