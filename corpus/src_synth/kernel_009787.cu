// task: Generate a sequence index for rapid lookup of peptide fragments (int, hash table)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq_len: int, length of the input sequence
// bounds: seq_len > 0
// launch: grid size: ceil(seq_len / blockDim.x), block size: any positive value

__device__ unsigned long long hash_function(int i) {
    return (unsigned long long)i * 131 + 53; // Simple hash function
}

extern "C" __global__ void kernel_entry(int* seq, int seq_len, int* index_table, unsigned long long* hash_values) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < seq_len) {
        int value = seq[i];
        unsigned long long h = hash_function(value);
        index_table[i] = h % seq_len; // Calculate index for the hash table
        // Removed __syncthreads() here
        hash_values[h % seq_len] = i; // Store the original index in the hash table
    }
}
