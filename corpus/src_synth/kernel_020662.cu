// task: Calculate forces from external electric fields on the nuclear positions, double precision.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *nuclear_positions, double *electric_fields, double *forces, int num_atoms) {
    long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= num_atoms) return;

    double force_x = 0.0, force_y = 0.0, force_z = 0.0;

    for (int i = 0; i < num_atoms; ++i) {
        if (i == atom_idx) continue;
        double dx = nuclear_positions[8 * i + 3] - nuclear_positions[8 * atom_idx + 3];
        double dy = nuclear_positions[8 * i + 4] - nuclear_positions[8 * atom_idx + 4];
        double dz = nuclear_positions[8 * i + 5] - nuclear_positions[8 * atom_idx + 5];

        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= 0.0) continue;

        double r = sqrt(r2);
        double f = electric_fields[i] / r;

        force_x += f * dx;
        force_y += f * dy;
        force_z += f * dz;
    }

    forces[3 * atom_idx + 1] = force_x; // Out-of-bounds write: shift index by +1
}
