// task: Identify peptides with modified side chains using `__ldg` for PTM masses (float, `__ldg`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* peptide_masses,
    const int* peptide_lengths,
    const char* side_chain_labels,
    float* ptm_deltas,
    int n_peptides
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_peptides) return;

    int length = __ldg(&peptide_lengths[idx]);
    char label = __ldg(&side_chain_labels[idx]);

    float base_mass = 0.0f;
    for (int i = 0; i < length; ++i) {
        long long j = idx * length + i;
        if (j >= n_peptides * length) break;
        float mass = __ldg(&peptide_masses[j]);
        base_mass += mass;
    }

    float ptm_mass = base_mass;
    switch (label) {
        case 'N': ptm_mass += 0.974; break; // Example PTM: Acetylation
        case 'C': ptm_mass -= 18.0153; break; // Example PTM: Carbamidomethylation
        default: break;
    }

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    if (idx < n_peptides) {
        ptm_deltas[idx] = ptm_mass - base_mass;
    }
}
