// task: Generate sequence logo data from a multiple sequence alignment.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sequences: pointer to an array of DNA sequences, each sequence is a null-terminated char array
// bounds: num_sequences > 0, max_sequence_length > 0
// launch: grid-stride loop with num_threads = max_sequence_length

extern "C" __global__ void kernel_entry(char** sequences, int* logo_data, int num_sequences, int max_sequence_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_sequence_length) return;

    int counts[4] = {0}; // ACGT

    for (int i = 0; i < num_sequences; ++i) {
        char nucleotide = sequences[i][idx];
        switch (nucleotide) {
            case 'A': counts[0]++; break;
            case 'C': counts[1]++; break;
            case 'G': counts[2]++; break;
            case 'T': counts[3]++; break;
        }
    }

    // Removed __syncthreads()
    logo_data[idx * 4 + 0] = counts[0];
    logo_data[idx * 4 + 1] = counts[1];
    logo_data[idx * 4 + 2] = counts[2];
    logo_data[idx * 4 + 3] = counts[3];
}
