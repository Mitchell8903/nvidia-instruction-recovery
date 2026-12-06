// task: Compute the number of unique peptide sequences per protein (int, atomic counter)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seqs: input peptide sequences, each sequence is a char array of length 10
// bounds: seqs must be padded to ensure all arrays are the same length (10)
// launch: grid size should match number of proteins; block size can be adjusted
extern "C" __global__ void kernel_entry(char* seqs, int* counts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    char current_seq[10];
    for (int i = 0; i < 10; ++i) {
        current_seq[i] = seqs[idx * 10 + i];
    }

    int unique_count = 0;
    for (long long j = 0; j < gridDim.x; ++j) {
        if (j == idx) continue;

        char compare_seq[10];
        for (int i = 0; i < 10; ++i) {
            compare_seq[i] = seqs[j * 10 + i];
        }

        bool is_unique = true;
        for (int k = 0; k < 10; ++k) {
            if (current_seq[k] != compare_seq[k]) {
                is_unique = false;
                break;
            }
        }

        if (is_unique) {
            atomicAdd(&counts[idx], 1);
        }
    }
}
