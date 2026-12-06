// task: 3D FVM unstructured grid cell update with neighbor lookups (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_cells: Pointer to double-precision cell data
//         d_neighbors: Pointer to int-precision neighbor indices
//         n_cells: Total number of cells
// bounds: Assume valid cell and neighbor indices within the grid
// launch: Grid-stride loop, no need for bounds checking in kernel

extern "C" __global__ void kernel_entry(double* d_cells, const int* d_neighbors, int n_cells) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cells) return;

    double cell_value = d_cells[idx];
    int neighbor_count = d_neighbors[idx];

    for (int i = 0; i < neighbor_count; ++i) {
        int neighbor_idx = d_neighbors[idx * 2 + 1 + i];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent thread
        cell_value += d_cells[neighbor_idx];
    }

    d_cells[idx] = cell_value / (neighbor_count + 1);
}
