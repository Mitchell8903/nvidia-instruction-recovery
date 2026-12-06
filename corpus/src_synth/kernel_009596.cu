// task: Identify peptides that span protein-protein interaction sites (char, sequence overlap)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq1: input protein 1 sequence, seq2: input protein 2 sequence, out: output peptide indices
// bounds: seq1 and seq2 are null-terminated strings of max length 1024 characters each
// launch: gridDim.x = 1, blockDim.x = min(1024, strlen(seq1) + strlen(seq2))
extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    for (int i = 0; i < 1024 - idx; ++i) {
        if (seq1[idx + i] == seq2[0]) {
            bool match = true;
            for (int j = 1; j <= 1024 && match; ++j) {
                if (idx + i + j >= 1024 || seq1[idx + i + j] != seq2[j]) {
                    match = false;
                }
            }
            out[threadIdx.x] = idx + i; // Removed __syncthreads() here
            return;
        }
    }
}
