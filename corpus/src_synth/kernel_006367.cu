// task: Perform a force field update using a coarse-grained grid (float, average forces over cells)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_force: input per-atom forces (float*), out_field: output field (float*), cell_size: float, num_cells: int, num_atoms: int
// bounds: 0 <= i < num_cells and 0 <= j < num_cells and 0 <= k < num_cells
// launch: num_blocks = ceil(num_cells / blockDim.x)

__device__ void update_cell(float *in_force, float *out_field, int cell_idx, int num_atoms) {
    int atom_start = cell_idx * num_atoms;
    int atom_end = min((cell_idx + 1) * num_atoms, num_atoms);
    
    if (atom_start >= atom_end) return;

    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    for (int i = atom_start; i < atom_end; ++i) {
        sum_x += in_force[i * 3];
        sum_y += in_force[i * 3 + 1];
        sum_z += in_force[i * 3 + 2];
    }

    // Remove the sync thread to introduce WAR race
    __syncthreads();

    out_field[cell_idx] = sqrtf(sum_x * sum_x + sum_y * sum_y + sum_z * sum_z);
}

extern "C" __global__ void kernel_entry(float *in_force, float *out_field, int cell_size, int num_cells) {
    int cell_idx = blockIdx.x;
    update_cell(in_force, out_field, cell_idx, num_cells);
}
