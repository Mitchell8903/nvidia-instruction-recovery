// task: Compute bond stretch forces (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* charges, float* forces, const int num_atoms) {
    const long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= num_atoms) return;

    float force_sum_x = 0.0f;
    float force_sum_y = 0.0f;
    float force_sum_z = 0.0f;

    for (int j = 0; j < num_atoms; ++j) {
        if (j == atom_idx) continue;

        const long long pos_jx = j * 3 + 0;
        const long long pos_jy = j * 3 + 1;
        const long long pos_jz = j * 3 + 2;

        float dx = positions[pos_jx] - positions[atom_idx * 3 + 0];
        float dy = positions[pos_jy] - positions[atom_idx * 3 + 1];
        float dz = positions[pos_jz] - positions[atom_idx * 3 + 2];

        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared == 0.0f) continue;

        float distance = __fsqrt_rn(distance_squared);
        float force_factor = charges[atom_idx] * charges[j] / distance_squared;

        force_sum_x += force_factor * dx;
        force_sum_y += force_factor * dy;
        force_sum_z += force_factor * dz;
    }

    forces[atom_idx * 3 + 0] = force_sum_x;
    forces[atom_idx * 3 + 1] = force_sum_y;
    forces[atom_idx * 3 + 2] = force_sum_z;
}
