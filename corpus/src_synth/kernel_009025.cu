// task: Batched adapter trimming from sequencing reads (char, string matching, out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int find_last_non_space(char* seq, int max_len) {
    for (int i = max_len - 1; i >= 0; --i) {
        if (seq[i] != ' ') return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(char** sequences, char** trimmed_sequences, int* sequence_lengths, int num_sequences, int max_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sequences) return;

    char* seq = sequences[idx];
    int len = sequence_lengths[idx];

    int last_non_space = find_last_non_space(seq, len);
    if (last_non_space == -1) {
        trimmed_sequences[idx][0] = '\0';
    } else {
        for (int i = 0; i <= last_non_space; ++i) {
            trimmed_sequences[idx][i] = seq[i];
        }
        trimmed_sequences[idx][last_non_space + 1] = '\0';
    }
}
