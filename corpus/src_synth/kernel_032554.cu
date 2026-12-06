// task: Ligand conformer RMSD matrix (float, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_rmsd, float* d_conformers, int n_conformers, int conformer_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_conformers) return;

    float rmsd = 0.0f;
    for (int i = 0; i < conformer_size; ++i) {
        float diff = d_conformers[idx * conformer_size + i] - d_conformers[(idx + 1) % n_conformers] * conformer_size + i;
        rmsd += diff * diff;
    }
    rmsd = sqrtf(rmsd / conformer_size);
    // Injected WAW data race
    d_rmsd[0] = rmsd;  // Removed conditional and replaced with a plain write to the same address
}
