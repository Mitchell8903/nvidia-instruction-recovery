// task: Build neighbor list from cell list, per atom (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N (int): number of atoms
//         cell_size (int): size of each cell
//         positions (float4[]): 3D positions of atoms
//         cells (int[]): cell list for each atom
//         neighbor_list (int[]): output neighbor list, pre-allocated
// bounds: N > 0, cell_size > 0
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x = any

extern "C" __global__ void kernel_entry(int N, int cell_size, float4* positions, int* cells, int* neighbor_list) {
    int atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= N) return;

    int cell_id = cells[atom_idx];
    int base_idx = cell_id * cell_size;

    for (int i = 0; i < N; ++i) {
        float4 pos_i = positions[i];
        float dx = pos_i.x - positions[atom_idx].x;
        float dy = pos_i.y - positions[atom_idx].y;
        float dz = pos_i.z - positions[atom_idx].z;

        int dist_x = abs(int(dx / cell_size));
        int dist_y = abs(int(dy / cell_size));
        int dist_z = abs(int(dz / cell_size));

        if (dist_x + dist_y + dist_z <= 1 && i != atom_idx) {
            neighbor_list[atom_idx * N + i] = 1; // WAW race here
        } else {
            neighbor_list[atom_idx * N + i] = 0;
        }
    }
}
