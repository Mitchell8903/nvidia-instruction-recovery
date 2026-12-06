// task: Compute theoretical fragment ion masses for peptides with fixed modifications (double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* peptide_masses, int num_peptides,
    const double* modifications, int num_modifications,
    double* fragment_ion_masses)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_peptides) return;

    double peptide_mass = peptide_masses[idx];
    for (int mod_idx = 0; mod_idx < num_modifications; ++mod_idx) {
        fragment_ion_masses[idx * num_modifications + mod_idx] = peptide_mass + modifications[mod_idx]; // OOB write here
    }
}
