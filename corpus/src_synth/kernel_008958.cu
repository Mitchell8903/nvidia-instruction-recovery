// task: Fused k-mer hash generation and insertion into shared hash table (int, linear probing)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 1024
#define MAX_PROBES 8

extern "C" __global__ void kernel_entry(const char* kmer_data, int* hash_table, int num_kmers) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_kmers) return;

    unsigned long long kmer_hash = 0;
    for (int i = 0; i < 16; ++i) { // Assuming k-mer length of 16
        kmer_hash = (kmer_hash * 257) + static_cast<unsigned char>(kmer_data[tid * 16 + i]);
    }

    int index = kmer_hash % TABLE_SIZE;
    for (int probe = 0; probe < MAX_PROBES; ++probe) {
        if (hash_table[index] == -1) { // Assuming -1 indicates an empty slot
            hash_table[index] = tid; // Removed __syncthreads() here
            return;
        }
        index = (index + 1) % TABLE_SIZE;
    }

    __threadfence(); // Ensure all writes are visible to other threads before returning
}
