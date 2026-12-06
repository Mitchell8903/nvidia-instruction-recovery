// task: Find last non-zero element per column (CSC, int, output row index)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input CSC matrix data, size: number of non-zero elements, cols: number of columns
// bounds: size is valid, cols > 0
// launch: at least one block per column, threads per block = 1

__device__ int find_last_non_zero(int* in_data, int size, int col) {
    int last_non_zero = -1;
    for (int i = size - 1; i >= 0; --i) {
        if (in_data[i] == col) {
            last_non_zero = i;
            break;
        }
    }
    return last_non_zero;
}

extern "C" __global__ void kernel_entry(int* in_data, int* out_indices, int size, int cols) {
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_idx >= cols) return;

    int last_non_zero = find_last_non_zero(in_data, size, col_idx);
    __syncthreads();  // Removed to introduce race
    if (last_non_zero != -1) {
        out_indices[col_idx] = in_data[last_non_zero];
    }
}
