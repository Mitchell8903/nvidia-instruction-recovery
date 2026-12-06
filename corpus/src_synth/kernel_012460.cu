// task: Sort COO entries by row and column indices (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* values: Input array of values to sort.
// bounds: values is a valid pointer for [0, N) where N is the number of elements.
// launch: 1D grid-stride loop with N threads.

extern "C" __global__ void kernel_entry(float* values, int* row_indices, int* col_indices, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int i = idx; i < N - 1; ++i) {
        int min_idx = i;
        for (int j = i + 1; j < N; ++j) {
            if ((row_indices[min_idx] > row_indices[j]) || 
                (row_indices[min_idx] == row_indices[j] && col_indices[min_idx] > col_indices[j])) {
                min_idx = j;
            }
        }
        if (min_idx != i) {
            float temp_value = values[i];
            int temp_row = row_indices[i];
            int temp_col = col_indices[i];

            // Removed __syncthreads()
            values[i] = values[min_idx];
            row_indices[i] = row_indices[min_idx];
            col_indices[i] = col_indices[min_idx];

            values[min_idx] = temp_value;
            row_indices[min_idx] = temp_row;
            col_indices[min_idx] = temp_col;
        }
    }
}
