// task: Build neighbor list from cell list, per cell block (int)
// injection_type: safe

// args:   cell_list: pointer to input cell list, nb_cells: number of cells, cell_size: size of each cell, neighbor_list: output neighbor list
// bounds: cell_list is valid for [0, nb_cells), cell_size > 0, neighbor_list is large enough to store all neighbors
// launch: grid stride loop over cells

extern "C" __global__ void kernel_entry(const int* cell_list, const int* cell_indices, const int nb_cells, int* neighbor_list) {
    long long cell_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_id >= nb_cells) return;

    int start_idx = cell_list[cell_id];
    int end_idx = cell_list[cell_id + 1];

    for (int i = start_idx; i < end_idx; ++i) {
        neighbor_list[i] = cell_indices[i];
    }
}
