// task: Batch computation of reverse complement for sequences of varying lengths.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to sequence data in char format, lengths - pointer to sequence lengths in int format, output_data - pointer to output buffer in char format
// bounds: input_data and lengths are valid for the same number of sequences, lengths[i] is non-negative and does not exceed 1024 for any i, input_data and output_data have enough space for results
// launch: gridDim.x * blockDim.x >= length of longest sequence

__device__ char reverse_complement(char base) {
    switch (base) {
        case 'A': return 'T';
        case 'T': return 'A';
        case 'C': return 'G';
        case 'G': return 'C';
        default:  return 'N'; // Handle unknown bases
    }
}

extern "C" __global__ void kernel_entry(char* input_data, int* lengths, char* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lengths[0]) return;

    int len = lengths[idx];
    for (int i = 0; i < len; ++i) {
        int pos = len - i - 1;
        output_data[pos] = reverse_complement(input_data[idx * 1024 + pos]); // WAW data race vulnerability
    }
}
