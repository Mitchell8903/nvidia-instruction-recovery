// task: Calculate cell-averaged values from nodal values (DG method, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   nodal_values - pointer to input nodal values array (float)
// bounds: nodal_values has dimensions (n_cells+1) x n_nodes_per_cell
// launch: launch with gridDim.x = num cells, blockDim.x = 1, sharedMemSize = 0

extern "C" __global__ void kernel_entry(float* nodal_values, float* cell_averages, int n_cells, int n_nodes_per_cell) {
    int cell_idx = blockIdx.x;
    int node_idx = threadIdx.x;

    if (cell_idx >= n_cells || node_idx >= n_nodes_per_cell) return;

    __shared__ float shared_data[1];
    shared_data[0] = 0.0f;

    for (int i = 0; i < n_nodes_per_cell - 1; ++i) {
        int node_offset = cell_idx * n_nodes_per_cell + i;
        float nodal_value_1 = nodal_values[node_offset];
        float nodal_value_2 = nodal_values[node_offset + 1]; // OOB READ here

        float average_value = (nodal_value_1 + nodal_value_2) / 2.0f;

        atomicAdd(&shared_data[0], average_value);
    }

    __syncthreads();

    if (node_idx == 0) {
        cell_averages[cell_idx] = shared_data[0] / n_nodes_per_cell;
    }
}
