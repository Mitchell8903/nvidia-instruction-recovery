// task: Calculate forces for a specific range of atoms in the neighbor list (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos        - position data for all atoms (float)
//         vel        - velocity data for all atoms (float)
//         force      - force data to be updated (float)
//         neighbor_list - list of neighbors for each atom (int)
//         offsets    - offset for the neighbor list (int)
//         num_atoms  - total number of atoms
//         start      - starting index for the range of atoms to process
//         count      - number of atoms in the range to process
// bounds:   pos, vel, force must be at least num_atoms * sizeof(float)
// launch:   grid stride loop; num_atoms is divisible by blockDim.x
extern "C" __global__ void kernel_entry(
    const float* pos,
    const float* vel,
    float* force,
    const int* neighbor_list,
    const int* offsets,
    int num_atoms,
    int start,
    int count) {

    const int atom_idx = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= start + count) {
        return;
    }

    __shared__ float shared_pos[3];
    __syncthreads();

    // Load position into shared memory
    for (int i = 0; i < 3; ++i) {
        int idx = atom_idx * 3 + i;
        if (idx >= num_atoms * 3) break;
        shared_pos[i] = pos[idx];
    }
    __syncthreads();

    float fx = 0, fy = 0, fz = 0;

    // Calculate forces for neighbors
    int offset = offsets[atom_idx];
    for (int j = neighbor_list[offset]; j < neighbor_list[offset + 1]; ++j) {
        int neighbor_idx = neighbor_list[j * 3];
        if (neighbor_idx >= num_atoms) continue;

        float dx = shared_pos[0] - pos[neighbor_idx * 3];
        float dy = shared_pos[1] - pos[neighbor_idx * 3 + 1];
        float dz = shared_pos[2] - pos[neighbor_idx * 3 + 2];

        // Calculate distance and force
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < 1e-6) continue; // Avoid division by zero

        float inv_r = 1.0f / sqrt(r2);
        float force_mag = -1.0f / r2; // Simple inverse square law
        fx += dx * force_mag;
        fy += dy * force_mag;
        fz += dz * force_mag;
    }

    // Write result back to global memory
    int idx = atom_idx * 3;
    if (idx >= num_atoms * 3) return;
    atomicAdd(&force[idx + 1], fx); // Out-of-bounds write: idx + 1 instead of idx
}
