// task: Count 'N' bases in multiple DNA sequences.
// injection_type: oob_write

#include <cuda_runtime.h>

#define BASES "ACGT"

__device__ int count_base(char* seq, int len, char base) {
    int count = 0;
    for (int i = 0; i <= len; ++i) { // Modify this line to introduce OOB write
        if (seq[i] == base) {
            ++count;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(char** sequences, int* lengths, int num_sequences, char target_base, int* results) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx < num_sequences) {
        int len = lengths[global_idx];
        if (len > 0) {
            char* seq = sequences[global_idx];
            int count = count_base(seq, len, target_base);
            results[global_idx] = count;
        } else {
            results[global_idx] = 0;
        }
    }
}
