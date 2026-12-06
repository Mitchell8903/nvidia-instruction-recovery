// task: Generate k-mer seeds from reference sequence (int, hashing, specific k-size)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ref_seq: Pointer to the reference sequence
//        seq_len: Length of the reference sequence
//        k_size: Size of each k-mer seed
// bounds: ref_seq is a valid pointer; seq_len > 0; k_size > 0 and <= seq_len
// launch: blockIdx.x * blockDim.x + threadIdx.x < seq_len - k_size + 1

__device__ unsigned int hash_kmer(const int* ref_seq, int k_size, long long idx) {
    unsigned int hash = 0;
    for (int i = 0; i < k_size; ++i) {
        hash = hash * 257 + ref_seq[idx + i];
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const int* ref_seq, int seq_len, int k_size, unsigned int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len - k_size + 1) {
        return;
    }
    
    unsigned int seed = hash_kmer(ref_seq, k_size, idx);
    output[idx] = seed;
}
