// task: Search for specific PTMs on peptides using neutral loss patterns (float, mass difference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* peptide_masses, float* ptm_masses, int* ptm_indices, float* neutral_losses, int* output_matches, int n_peptides, int n_ptms, float tolerance) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid >= n_peptides) return;

    for (int i = 0; i < n_ptms; ++i) {
        const float peptide_mass = peptide_masses[pid];
        const float ptm_mass = ptm_masses[i];
        const float neutral_loss = neutral_losses[i];

        if (fabs(peptide_mass - ptm_mass - neutral_loss) <= tolerance) {
            output_matches[pid * n_ptms + i] = 1;
        } else {
            output_matches[pid * n_ptms + i] = 0;
        }
    }
}
