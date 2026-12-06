// task: Generate a list of all possible b/y ion pairs for a peptide (float, combinatorial)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   peptides: input array of peptides represented as floating-point values
// bounds: peptides is at least 2 elements long
// launch: grid size = 1, block size = number of peptide pairs to generate

extern "C" __global__ void kernel_entry(float* peptides, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    const int n_peptides = 2; // Fixed for simplicity, can be a parameter
    if (idx >= n_peptides * (n_peptides - 1) / 2) return;

    int pair_idx = idx * 2;
    output[pair_idx] = peptides[0]; // Removed __syncthreads() here
    output[pair_idx + 1] = peptides[1];

    __syncthreads(); // Added back here
}
