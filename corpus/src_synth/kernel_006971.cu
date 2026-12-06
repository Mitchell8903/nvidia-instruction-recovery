// task: Update cell list indices for particles that crossed cell boundaries (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pids: particle IDs, pos: positions, dx: displacement, n_parts: number of particles, n_cells: number of cells
// bounds: 0 <= pid < n_parts, 0 <= pos_x, pos_y, pos_z < cell_size * n_cells
// launch: (n_parts + 255) / 256, 1

__device__ int get_cell_index(float pos, int cell_size) {
    return (int)(pos / cell_size);
}

extern "C" __global__ void kernel_entry(int* pids, float* pos, float dx, int n_parts, int n_cells, int cell_size) {
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= n_parts) return;

    int x_cell = get_cell_index(pos[3 * pid], cell_size);
    int y_cell = get_cell_index(pos[3 * pid + 1], cell_size);
    int z_cell = get_cell_index(pos[3 * pid + 2], cell_size);

    float new_x = pos[3 * pid] + dx;
    float new_y = pos[3 * pid + 1] + dx;
    float new_z = pos[3 * pid + 2] + dx;

    int new_x_cell = get_cell_index(new_x, cell_size);
    int new_y_cell = get_cell_index(new_y, cell_size);
    int new_z_cell = get_cell_index(new_z, cell_size);

    if (x_cell != new_x_cell || y_cell != new_y_cell || z_cell != new_z_cell) {
        pids[pid] += (new_x_cell - x_cell) + (new_y_cell - y_cell) * n_cells + (new_z_cell - z_cell) * n_cells * n_cells;
    }

    // Remove the synchronization barrier
    // __syncthreads();
}
