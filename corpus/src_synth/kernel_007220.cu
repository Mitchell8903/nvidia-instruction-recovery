// task: Refine tagged cells by interpolating parent values (float, AMR)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* parent_values - pointer to parent cell values array (input)
//         float* child_values  - pointer to child cell values array (output)
//         int*   parent_cells   - pointer to parent cell indices array (input)
//         int*   child_cells    - pointer to child cell indices array (input)
//         int    num_children   - number of child cells to refine
// bounds: parent_values, child_values, parent_cells, child_cells are valid arrays
// launch: 1D grid with block size based on num_children

__device__ float interpolate(float parent_val, float parent_dist) {
    return (parent_val * parent_dist) / (parent_dist + 1.0f);
}

extern "C" __global__ void kernel_entry(
    float* parent_values,
    float* child_values,
    int*   parent_cells,
    int*   child_cells,
    int    num_children
) {
    int child_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (child_index >= num_children) {
        return;
    }

    int child_cell = child_cells[child_index];
    int parent_cell = parent_cells[child_cell];

    float parent_val = parent_values[parent_cell]; // Out-of-bounds READ here
    float parent_dist = 1.0f; // Assuming uniform distance for simplicity

    child_values[child_cell] = interpolate(parent_val, parent_dist);

    __syncthreads();
}
