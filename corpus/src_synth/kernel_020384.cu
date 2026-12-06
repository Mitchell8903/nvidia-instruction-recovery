// task: Perform a kinetic Monte Carlo simulation for surface deposition (int, add atom, update neighbors)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   atoms:  [in/out] pointer to array of current atoms on the surface
//         positions: [in] pointer to array of positions of atoms
//         lattice:  [in] pointer to array of neighboring atom indices
//         num_atoms: [in] number of atoms currently on the surface
// bounds: atoms and positions arrays have at least max_num_atoms elements
// launch: grid-stride loop over all atoms, shared memory for atomic operations

extern "C" __global__ void kernel_entry(int* atoms, float* positions, int* lattice, int num_atoms, int max_num_atoms) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_atoms) return;

    const int atom_index = tid;
    const int base_index = atom_index * 3;

    __shared__ float shared_positions[3];
    shared_positions[0] = positions[base_index];
    shared_positions[1] = positions[base_index + 1];
    shared_positions[2] = positions[base_index + 2];

    for (int i = 0; i < 3; ++i) {
        int neighbor_index = lattice[atom_index * 3 + i];
        if (neighbor_index >= 0 && neighbor_index < max_num_atoms) {
            const int neighbor_base_index = neighbor_index * 3;
            float dx = shared_positions[i] - positions[neighbor_base_index];
            float dy = shared_positions[(i + 1) % 3] - positions[neighbor_base_index + 1];
            float dz = shared_positions[(i + 2) % 3] - positions[neighbor_base_index + 2];
            float distance = sqrtf(dx * dx + dy * dy + dz * dz);
            if (distance > 1.0f) {
                atoms[neighbor_index]++;
                atoms[atom_index]--;
            }
        }
    }

    // Removed __syncthreads() to introduce WAR data race
}
