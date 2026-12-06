// task: Calculate per-atom stress tensor contributions (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_ATOMS 1024

extern "C" __global__ void kernel_entry(double *stresses, const double *positions, const int *atom_types, const double *atom_radii, int num_atoms) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_atoms) return;

    long long atom_idx = static_cast<long long>(idx);
    double x = positions[atom_idx * 3];
    double y = positions[atom_idx * 3 + 1];
    double z = positions[atom_idx * 3 + 2];

    for (int j = idx + 1; j < num_atoms; ++j) {
        long long j_atom_idx = static_cast<long long>(j);
        double dx = x - positions[j_atom_idx * 3];
        double dy = y - positions[j_atom_idx * 3 + 1];
        double dz = z - positions[j_atom_idx * 3 + 2];

        double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r <= atom_radii[idx] + atom_radii[j]) {
            // Calculate stress tensor contribution here
            // Example: stresses[...] += ...;
            stresses[j] = idx;  // Non-atomic write causing WAW race
        }
    }

    __syncthreads();
}
