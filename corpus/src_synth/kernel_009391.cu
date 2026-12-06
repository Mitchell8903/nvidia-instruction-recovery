// task: Find common superstrings of length L for a set of sequences.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* __restrict__ sequences,  // input sequences
    int seq_len,                          // length of each sequence
    int num_seqs,                         // number of sequences
    int L,                                // length of superstrings to find
    char* __restrict__ output)            // output common superstrings
{
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_seqs) return;

    const char* seq = &sequences[global_id * seq_len];
    for (int i = 0; i <= seq_len - L; ++i) {
        bool common = true;
        for (int j = 0; j < num_seqs && common; ++j) {
            if (j != global_id) {
                const char* other_seq = &sequences[j * seq_len];
                bool match = false;
                for (int k = 0; k < L; ++k) {
                    if (seq[i + k] != other_seq[i + k]) {
                        match = false;
                        break;
                    }
                }
                if (!match) common = false;
            }
        }
        if (common) {
            for (int k = 0; k < L; ++k) {
                output[global_id * L + k] = seq[i + k];
            }
            return;
        }
    }
}
