// task: Calculate the number of protein isoforms detected (int, unique sequence count)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seqs: pointer to the sequences array [char*], len: length of each sequence [int], num_seqs: total number of sequences [int]
// bounds: seqs is not null, len > 0, num_seqs > 0
// launch: grid-stride loop over sequences

__device__ bool is_unique(char* seq1, char* seq2, int len) {
    for (int i = 0; i < len; ++i) {
        if (seq1[i] != seq2[i]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(char** seqs, int* unique_counts, int len, int num_seqs) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_seqs) return;

    bool is_new = true;
    for (int j = 0; j <= tid; ++j) { // Out-of-bounds read here
        if (is_unique(seqs[tid], seqs[j], len)) {
            is_new = false;
            break;
        }
    }

    if (is_new) unique_counts[tid] = 1;
}
