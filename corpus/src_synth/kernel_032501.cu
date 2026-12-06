// task: Bond length update (float, constraint projection, iterative)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - float* pointer to atomic positions (nx3), constraints - float* pointer to bond length constraints (n_constraints)
// bounds: n_atoms > 0, n_constraints > 0
// launch: grid size >= ceil(n_atoms / blockDim.x)

extern "C" __global__ void kernel_entry(float* pos, float* constraints, int n_atoms) {
    int atom_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_id >= n_atoms) return;

    const float eps = 1e-6f; // small epsilon for numerical stability
    const int max_iter = 100; // maximum number of iterations

    // Iterate to update bond length constraints
    for (int iter = 0; iter < max_iter; ++iter) {
        float x[3], y[3];
        x[0] = pos[atom_id * 3 + 0];
        x[1] = pos[atom_id * 3 + 1];
        x[2] = pos[atom_id * 3 + 2];

        // Assume we have a single bond constraint for simplicity
        int bond_id = atom_id % n_atoms; // Simplified assumption: each atom is bonded with itself
        float desired_length = constraints[bond_id];

        // Project the position to satisfy the bond length constraint
        float dx, dy, dz;
        dx = x[0] - pos[bond_id * 3 + 0];
        dy = x[1] - pos[bond_id * 3 + 1];
        dz = x[2] - pos[bond_id * 3 + 2];

        float current_length = sqrtf(dx * dx + dy * dy + dz * dz);
        if (current_length > desired_length) {
            float scale = (desired_length + eps) / (current_length + eps);
            x[0] -= scale * dx;
            x[1] -= scale * dy;
            x[2] -= scale * dz;
        } else if (current_length < desired_length - eps) {
            float scale = (desired_length - eps) / (current_length + eps);
            x[0] += scale * dx;
            x[1] += scale * dy;
            x[2] += scale * dz;
        }

        // Write back the updated position
        pos[atom_id * 3 + 0] = x[0];
        pos[bond_id * 3 + 1] = x[1]; // WAW race: Multiple threads write to pos[bond_id * 3 + 1]
        pos[bond_id * 3 + 2] = x[2]; // WAW race: Multiple threads write to pos[bond_id * 3 + 2]
    }
}
