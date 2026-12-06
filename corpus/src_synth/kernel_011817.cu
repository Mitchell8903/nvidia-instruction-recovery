// task: Chained hash table lookup (float key) using custom float hash and global lists
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* keys - input array of keys to look up
//         int* values - output array to store found values
//         float* table_keys - global array containing hash table keys
//         float* table_values - global array containing hash table values
//         long long* offsets - global array containing offsets into the hash table
//         long long size - number of elements in the input arrays
//         int num_buckets - number of buckets in the hash table
// bounds: 0 <= i < size for all valid indices i
// launch: At least one block, each thread processes an element of keys and values

__device__ float custom_hash(float key, int num_buckets) {
    return fmodf(key * 12345.6789f, num_buckets);
}

extern "C" __global__ void kernel_entry(const float* keys, int* values,
                                        const float* table_keys, const float* table_values,
                                        const long long* offsets, long long size,
                                        int num_buckets) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float key = keys[idx];
    int hash_value = static_cast<int>(custom_hash(key, num_buckets));
    long long bucket_offset = offsets[hash_value];

    for (int i = 0; i < num_buckets; ++i) {
        // Removed __syncthreads()
        if (bucket_offset + i >= num_buckets * size) break;
        float table_key = table_keys[bucket_offset + i];
        if (table_key == key) {
            values[idx] = static_cast<int>(table_values[bucket_offset + i]);
            return;
        }
    }

    values[idx] = -1; // Not found
}
