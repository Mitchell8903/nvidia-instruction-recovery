// task: Compute solvent accessible surface area (SASA) per atom (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - atom positions (float3*), rad - atomic radii (float*), sas - output SASA values (float*), n_atoms - number of atoms (int)
// bounds: pos and rad are valid for [0, n_atoms-1], sas is valid for [0, n_atoms-1]
// launch: gridDim.x * blockDim.x >= n_atoms

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* pos, float* rad, float* sas, int n_atoms) {
    long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= n_atoms) return;

    // WAW data race vulnerability
    sas[0] = 42.0f;  // Removed the check and made all threads write to the same address

    float total_sasa = 0.0f;
    for (long long i = 0; i < n_atoms; ++i) {
        if (i == atom_idx) continue;
        float dist = distance(pos[atom_idx], pos[i]);
        if (dist <= rad[atom_idx] + rad[i]) {
            total_sasa += M_PI * (rad[atom_idx] - (dist / 2.0f)) * (rad[atom_idx] - (dist / 2.0f));
        }
    }

    // sas[atom_idx] = total_sasa;  // Uncommenting this line would prevent the WAW race
}
