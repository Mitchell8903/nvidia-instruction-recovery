// task: Bloom filter based pre-check for linear probing lookup (int key)
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOOM_FILTER_SIZE 1024

__device__ bool check_bloom_filter(int* bloom_filter, int key) {
    // Bloom filter indices
    long long idx1 = key % BLOOM_FILTER_SIZE;
    long long idx2 = (key / BLOOM_FILTER_SIZE) % BLOOM_FILTER_SIZE;

    // Check if the bits are set in the bloom filter
    return (bloom_filter[idx1] & 1) && (bloom_filter[idx2] & 2);
}

extern "C" __global__ void kernel_entry(int* keys, int* results, int* bloom_filter, int num_keys) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_keys) {
        return;
    }

    // Key to lookup
    int key = keys[idx];

    // Perform the bloom filter check
    bool is_possible_hit = check_bloom_filter(bloom_filter, key);

    // Set result based on bloom filter check
    results[idx] = is_possible_hit ? 1 : 0;

    // Inject out-of-bounds write vulnerability
    if (key == num_keys - 1) {
        bloom_filter[BLOOM_FILTER_SIZE] = 1; // Out-of-bounds write
    }
}
