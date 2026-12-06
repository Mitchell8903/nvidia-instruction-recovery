// task: Reorder COO non-zeros by row major order (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   coo_rows: input row indices, coo_cols: input column indices, coo_vals: input values, output_indices: output indices, output_values: output values
// bounds: non-empty COO data, coo_rows and coo_cols have the same length, output_indices and output_values have enough space for all elements
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(const float* coo_rows, const float* coo_cols, const float* coo_vals, float* output_indices, float* output_values) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int n = gridDim.x * blockDim.x;

    for (int i = tid; i < n; i++) {
        int row = static_cast<int>(coo_rows[i]);
        int col = static_cast<int>(coo_cols[i]);

        // Ensure bounds are checked
        if (row >= 0 && row < gridDim.y && col >= 0 && col < blockDim.x) {
            output_indices[row * blockDim.x + col] = coo_cols[i];
            output_values[row * blockDim.x + col] = coo_vals[i];
        }

        // Introduce out-of-bounds read
        if (i == n - 1) {
            float value = coo_vals[n];  // Out-of-bounds access
        }
    }
}
