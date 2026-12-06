// task: Compute the theoretical charge distribution of a peptide (int, float, pKa values)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   peptide: pointer to an array of charge states (int), n_residues: number of residues (int)
// bounds: peptide is allocated with sufficient space for n_residues elements, n_residues > 0
// launch: gridDim.x * blockDim.x >= n_residues

__device__ float compute_charge(int state) {
    // Example charge calculation based on pKa values
    if (state == 0) return -1.0f; // Aspartic Acid, Glutamic Acid
    else if (state == 1) return 1.0f; // Lysine, Arginine
    else return 0.0f; // Others
}

extern "C" __global__ void kernel_entry(int* peptide, int n_residues) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_residues) return;

    float charge = compute_charge(peptide[idx]);
    // Store the computed charge back to global memory
    peptide[idx] = static_cast<int>(charge);
}
