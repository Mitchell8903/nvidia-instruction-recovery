// task: Determine 1D Elementary Cellular Automata Rule 110 next state for int8 cells with fixed boundaries.
// injection_type: safe

#include <cuda_runtime.h>

// args:   rule: int32_t - Cellular Automata Rule 110 rule number, cell_data: const int8_t* - Input cell data, output_data: int8_t* - Output cell data
// bounds: num_cells: int32_t - Number of cells in the input and output arrays, max_num_cells: int32_t - Maximum possible number of cells (to prevent out-of-bounds access)
// launch: grid_size * block_size <= max_num_cells

__device__ int8_t ca_rule_110(int8_t left, int8_t current, int8_t right) {
    return ((left == 1 && current == 0 && right == 0) ||
            (left == 0 && current == 1 && right == 0) ||
            (left == 0 && current == 0 && right == 1) ||
            (left == 1 && current == 1 && right == 1)) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(int32_t rule, const int8_t* cell_data, int8_t* output_data, int32_t num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_cells) {
        int8_t left = idx > 0 ? cell_data[idx - 1] : cell_data[num_cells - 1];
        int8_t current = cell_data[idx];
        int8_t right = idx < num_cells - 1 ? cell_data[idx + 1] : cell_data[0];

        output_data[idx] = ca_rule_110(left, current, right);
    }
}
