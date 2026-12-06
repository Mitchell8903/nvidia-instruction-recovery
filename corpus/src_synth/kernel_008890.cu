// task: Generate k-mer seeds from query sequence (int, hashing, specific k-size)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   query: input query sequence as an array of integers
// bounds: 0 <= i < len(query) for valid indices, len(query) is power of two
// launch: grid-stride loop over query length, block size must be power of two

__device__ unsigned int hash_kmer(const int* query, int idx, int k) {
    unsigned int hash = 0;
    for (int i = 0; i < k; ++i) {
        hash = (hash << 4) + query[idx + i];
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const int* query, int* seeds, int len, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len - k + 1) {
        seeds[idx] = hash_kmer(query, idx, k); // Removed synchronization barrier
    }
}
