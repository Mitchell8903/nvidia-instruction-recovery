// task: Ligand conformer storage (float, memory packing)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_conformers, int n_conformers, int n_atoms) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_conformers * n_atoms)) return;

    // Unpack indices
    const int conformer_idx = static_cast<int>(idx / n_atoms);
    const int atom_idx = static_cast<int>(idx % n_atoms);

    // Example operation: store a simple value for demonstration purposes
    d_conformers[idx] = static_cast<float>(conformer_idx) * 0.1f + static_cast<float>(atom_idx) * 0.01f; // Removed __syncthreads()
}
