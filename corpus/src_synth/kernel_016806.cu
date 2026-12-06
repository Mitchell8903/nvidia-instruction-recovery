// task: Evolve 1D Elementary Cellular Automata (generic N-rule) next state for int8 cells with periodic boundaries using bit-packed states.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ char evolve_cell(char left, char cell, char right, const char* rules) {
    char mask = (left << 2) | (cell << 1) | right;
    return rules[mask];
}

extern "C" __global__ void kernel_entry(char* d_cells, int width, const char* rules) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        char left = d_cells[(x - 1 + width) % width];
        char cell = d_cells[x];
        char right = d_cells[(x + 1) % width];
        d_cells[x] = evolve_cell(left, cell, right, rules);
    }
}
