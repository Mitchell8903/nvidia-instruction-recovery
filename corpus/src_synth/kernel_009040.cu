// task: Search for gapped k-mer matches using a sparse index (int, specific gapping pattern)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_query: pointer to query sequence
//         query_len: length of query sequence
//         d_index: pointer to sparse index
//         index_len: number of elements in the index
//         kmer_size: size of k-mer
//         gap_pattern: pattern for allowed gaps (e.g., "10" means one gap between kmers)
// bounds: query_len is at least kmer_size, index_len is positive
// launch: grid-stride loop, 1 block per element in d_query

__device__ bool check_gapped_kmer(int* index, int index_len, int kmer_size, const char* gap_pattern) {
    for (int i = 0; i < kmer_size; ++i) {
        if (gap_pattern[i] == '1') {
            int idx = index[i];
            if (idx < 0 || idx >= index_len) return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(char* d_query, int query_len, int* d_index, int index_len, int kmer_size, const char* gap_pattern) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < query_len - kmer_size + 1) {
        bool match = true;
        for (int i = 0; i < kmer_size && match; ++i) {
            if (d_query[tid + i] != d_index[i]) {
                match = check_gapped_kmer(d_index, index_len, kmer_size, gap_pattern);
                // WAW data race vulnerability
                atomicAdd((int*)&d_index[0], 1); // Non-atomic write instead of atomicAdd
            }
        }
        // Assuming there's some host code to handle the results
    }
}
