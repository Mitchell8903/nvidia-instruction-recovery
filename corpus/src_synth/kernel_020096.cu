// task: Generate neighbor list for MD simulation (max 128 neighbors, int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* positions, // [N][3] - atom positions
    float* cutoff,   // scalar - neighbor cutoff distance
    int* neighbor_list, // [N][128] - output neighbor list
    int* count       // [N] - number of neighbors for each atom
) {
    int atom_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_id >= gridDim.x * blockDim.x) return;

    const int N = gridDim.x * blockDim.x; // total number of atoms

    float cutoff_squared = *cutoff * *cutoff;
    int neighbor_count = 0;

    for (int i = 0; i < N; ++i) {
        if (i == atom_id) continue;

        float dx = positions[atom_id * 3 + 0] - positions[i * 3 + 0];
        float dy = positions[atom_id * 3 + 1] - positions[i * 3 + 1];
        float dz = positions[atom_id * 3 + 2] - positions[i * 3 + 2];

        float distance_squared = dx * dx + dy * dy + dz * dz;

        if (distance_squared <= cutoff_squared) {
            neighbor_list[atom_id * 128 + neighbor_count] = i; // WAW race introduced here
            ++neighbor_count;
            if (neighbor_count >= 128) break; // max neighbors reached
        }
    }

    count[atom_id] = neighbor_count;
}
