// task: Determine 2D Totalistic CA next state for `int8` cells with von Neumann neighborhood and periodic boundaries, using multiple rule sets based on cell type.
// injection_type: oob_write

// args:   grid_size: int2 - dimensions of the grid (width, height)
//         cell_type: int* - array of cell types, 0 for empty, 1 for alive
//         rule_set: int* - array of rule sets, each set contains 9 elements (8 neighbors + self)
//         input_grid: int8_t** - double pointer to the current grid state
//         output_grid: int8_t** - double pointer to store the next grid state
// bounds: cell_type and rule_set have size `grid_size.x * grid_size.y`
// launch: block_size should match grid_size

extern "C" __global__ void kernel_entry(int2 grid_size, const int* cell_type, const int* rule_set, const int8_t** input_grid, int8_t** output_grid) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size.x || y >= grid_size.y) return;

    int index = y * grid_size.x + x;
    int type_index = cell_type[index];
    const int* rule = &rule_set[type_index * 9];

    int8_t sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;

            long long nx = (x + j + grid_size.x) % grid_size.x;
            long long ny = (y + i + grid_size.y) % grid_size.y;

            int neighbor_index = ny * grid_size.x + nx;
            sum += input_grid[type_index][neighbor_index];
        }
    }

    output_grid[type_index][index + 1] = sum == rule[8]; // Out-of-bounds write
}
