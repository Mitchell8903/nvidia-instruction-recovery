// task: Protein pI calculation (double, amino acid charges)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pI_values: output array of calculated pIs, charges: input array of amino acid charges, n_residues: number of residues
// bounds: pI_values and charges must be allocated with sufficient space for n_residues elements each. n_residues > 0.
// launch: gridDim.x * blockDim.x >= n_residues

extern "C" __global__ void kernel_entry(double* pI_values, const double* charges, int n_residues) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_residues) return;

    // Example calculation: pI is the charge divided by a constant factor for simplicity
    pI_values[idx] = charges[idx] / 1.0; // Simplified calculation, replace with actual pI formula

    // Removed __syncthreads() here to introduce raw data race
}
