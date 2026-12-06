// task: Convert DIA to COO format (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dia_values, int* dia_offsets, float* coo_vals, int* coo_row, int* coo_col, int num_rows) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_rows) {
        const int offset = dia_offsets[idx];
        for (int j = 0; j <= offset; ++j) { // Change to 'j <= offset'
            const int col = idx - j;
            if (col >= 0) {
                coo_vals[idx * num_rows + col] = dia_values[j]; // Shift read index by +1
                coo_row[idx * num_rows + col] = idx;
                coo_col[idx * num_rows + col] = col;
            }
        }
    }
}
