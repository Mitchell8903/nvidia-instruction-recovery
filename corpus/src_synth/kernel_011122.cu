// task: Hash join build phase for int32 keys with pre-computed hash values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys: input array of keys (int32), hash_values: input array of hash values (int32)
// bounds: keys and hash_values must be at least 'size' elements long, where size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x should be >= size

__device__ void store_with_hash(int* __restrict__ output_keys, int* __restrict__ output_hashes, int key, int hash_value, int tid) {
    const int bucket_size = 1024; // Fixed bucket size for simplicity
    int bucket_index = hash_value % bucket_size;
    int bucket_offset = atomicAdd(&output_keys[bucket_index * bucket_size], 1);
    if (bucket_offset < bucket_size) {
        output_hashes[(bucket_index * bucket_size) + bucket_offset] = hash_value; // Removed __syncthreads() here
        output_keys[(bucket_index * bucket_size) + bucket_offset] = key;
    }
}

extern "C" __global__ void kernel_entry(const int* keys, const int* hash_values, int* output_keys, int* output_hashes, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int base_index = bid * blockDim.x + tid;

    if (base_index < size) {
        store_with_hash(output_keys, output_hashes, keys[base_index], hash_values[base_index], tid);
    }
}
