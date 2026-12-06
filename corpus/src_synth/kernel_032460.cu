// task: K-mer exact matching (int, hash table probe)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* hash_table, int* output, int kmer_size, int table_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= table_size) return;

    int key = 0;
    for (int i = 0; i < kmer_size; ++i) {
        key = (key << 4) | input[idx + i];
    }

    // Missing __syncthreads() here
    output[idx] = hash_table[key]; // WAR data race: thread A may write before B has finished reading
}
