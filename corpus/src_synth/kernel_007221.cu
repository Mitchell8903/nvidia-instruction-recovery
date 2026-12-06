// task: Coarsen cells by averaging child values (float, AMR)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   parent_value_out  - output value for parent cell
//         child_values_in   - input values of child cells
// bounds: parent and child indices are within valid grid bounds
// launch: 1D block, 1D grid with grid size equal to the number of parent cells

__device__ float avg_child_values(const float* child_values_in, int num_children) {
    float sum = 0.0f;
    for (int i = 0; i <= num_children; ++i) { // Out-of-bounds read here
        sum += child_values_in[i];
    }
    return sum / num_children;
}

extern "C" __global__ void kernel_entry(float* parent_value_out, const float* child_values_in, int num_children_per_parent) {
    int parent_idx = blockIdx.x;

    // Bounds check
    if (parent_idx >= gridDim.x) {
        return;
    }

    // Calculate the average of child values and store in parent cell
    float avg_value = avg_child_values(&child_values_in[parent_idx * num_children_per_parent], num_children_per_parent);
    parent_value_out[parent_idx] = avg_value;

    __syncthreads();
}
