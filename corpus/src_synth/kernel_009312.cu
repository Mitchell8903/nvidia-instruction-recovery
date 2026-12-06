// task: Count mismatches and indels for aligned reads based on CIGAR.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   read1: Pointer to the first read sequence
//         read2: Pointer to the second read sequence
//         cigar: Pointer to the CIGAR string
//         lengths: Array of lengths for each alignment
//         num_alignments: Number of alignments to process
// bounds: lengths[i] is the length of the i-th alignment
// launch: (block_size, num_blocks)
extern "C" __global__ void kernel_entry(char* read1, char* read2, unsigned char* cigar, int* lengths, int num_alignments) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_alignments) return;

    const int len = lengths[idx];
    __shared__ char s_read1[256], s_read2[256];

    // Load reads into shared memory
    if (threadIdx.x < len) {
        s_read1[threadIdx.x] = read1[idx * len + threadIdx.x];
        s_read2[threadIdx.x] = read2[idx * len + threadIdx.x];
    }

    int mismatches = 0;
    int indels = 0;

    // Process CIGAR string
    for (int i = 0; i < len; ++i) {
        const unsigned char op = cigar[idx * len + i];
        switch (op >> 4) {
            case 0: // M or X
                if (s_read1[i] != s_read2[i]) mismatches++;
                break;
            case 1: // I
                indels++;
                break;
            case 2: // D
                indels++;
                break;
        }
    }

    // Write results back to global memory (if needed)
}
