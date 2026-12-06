// task: Amino acid hydrophobicity calculation (float, lookup table)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input array of amino acids represented as integers [0-21]
// bounds: 0 <= x[i] < 22 for all i in [0, n)
// launch: grid-stride loop over elements; each thread processes one element

__device__ float lookup_hydrophobicity(int aa) {
    static const float hydrophobicity_table[22] = {
        -1.8f,  // Alanine
        -3.5f,  // Cysteine
        -0.4f,  // Aspartic Acid
        -1.9f,  // Glutamic Acid
        1.8f,   // Phenylalanine
        -2.5f,  // Glycine
        3.5f,   // Histidine
        0.6f,   // Isoleucine
        -3.2f,  // Lysine
        -1.8f,  // Methionine
        -1.9f,  // Asparagine
        -2.5f,  // Glutamine
        -0.7f,  // Arginine
        -1.4f,  // Serine
        2.8f,   // Tyrosine
        3.2f,   // Valine
        -4.5f,  // Threonine
        -3.9f,  // Tryptophan
        -0.4f,  // Cysteine (repeated)
        1.8f    // Phenylalanine (repeated)
    };
    return hydrophobicity_table[aa];
}

extern "C" __global__ void kernel_entry(int* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = lookup_hydrophobicity(x[i]);  // Missing __syncthreads() here
    }
}
