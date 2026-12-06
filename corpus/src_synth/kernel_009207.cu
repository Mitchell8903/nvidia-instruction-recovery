// task: K-mer indexing for reference genome, write `(k-mer, position)` pairs.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   char *genome - reference genome sequence (1D array of chars)
// bounds: genome size is a multiple of 256
// launch: gridDim.x = ceil(genome_size / blockDim.x)

extern "C" __global__ void kernel_entry(char *genome, short *kmer_positions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long genome_size = blockDim.x * gridDim.x;

    if (idx >= genome_size) return;

    char kmer[5]; // Assuming max k-mer length of 4
    for (int i = 0; i <= 4; ++i) { // Injected change: change 'i < 4' to 'i <= 4'
        kmer[i] = genome[idx + i];
    }
    kmer[4] = '\0';

    short position = idx;
    kmer_positions[(kmer[0] << 28) | (kmer[1] << 24) | (kmer[2] << 20) | (kmer[3] << 16)] = position;

    __syncthreads();
}
