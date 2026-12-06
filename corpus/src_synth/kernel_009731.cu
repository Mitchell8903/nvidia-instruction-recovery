// task: Extract all b-ions for a peptide, including neutral losses (float, combinatorial losses)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* b_ions, const float* peptide_masses, const float* neutral_losses, int num_peptides, int num_neutral_losses) {
    int peptide_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (peptide_idx >= num_peptides) return;

    for (int loss_idx = 0; loss_idx < num_neutral_losses; ++loss_idx) {
        float b_ion = peptide_masses[peptide_idx] - neutral_losses[loss_idx];
        if (b_ion > 0.0f) {
            b_ions[peptide_idx * num_neutral_losses + loss_idx] = b_ion;
        }
    }
}
