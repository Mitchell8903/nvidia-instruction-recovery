// task: Compute the theoretical mass of a protein with all possible PTM combinations (double, combinatorial, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* masses, char* ptms, int* counts, int n_proteins, int n_ptms) {
    const int protein_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (protein_id >= n_proteins) return;

    double total_mass = 0.0;
    for (int ptm_id = 0; ptm_id < n_ptms; ++ptm_id) {
        if (counts[protein_id * n_ptms + ptm_id] > 0) {
            total_mass += counts[protein_id * n_ptms + ptm_id] * masses[ptm_id];
        }
    }

    double* mass_ptr = reinterpret_cast<double*>(masses);
    // Missing __syncthreads() here
    mass_ptr[protein_id] = static_cast<char>(total_mass);
}
