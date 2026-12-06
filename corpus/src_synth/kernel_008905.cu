// task: Pre-calculate lookup table for k-mer hash values (int, fixed k-size)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seqs: input sequence data (char*), n_seqs: number of sequences (int), seq_len: length of each sequence (int)
// bounds: seqs is allocated with sufficient space, n_seqs > 0, seq_len > 0
// launch: at least one block per sequence, threads per block >= k

__device__ unsigned int hash_kmer(const char* seq, int k) {
    unsigned int hash = 0;
    for (int i = 0; i < k; ++i) {
        hash = hash * 4 + (seq[i] - 'A');
    }
    return hash;
}

extern "C" __global__ void kernel_entry(char* seqs, int* hashes, int n_seqs, int seq_len, int k) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_seqs)) return;

    const char* seq = seqs + idx * seq_len;
    unsigned int hash = hash_kmer(seq, k);
    hashes[idx + 1] = hash;  // Out-of-bounds write
}
