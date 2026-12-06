// task: Permute columns of CSR matrix (in-place index update) (int)
// injection_type: war_data_race

// args:   A_row_indices, A_col_indices, permutation_array, num_rows, num_cols
// bounds: A_row_indices is valid for 0 <= i < num_rows + 1
//         A_col_indices is valid for 0 <= j < A_row_indices[i]
//         permutation_array is valid for 0 <= k < num_cols
// launch: (num_rows * warp_size) x 1 threads, grid-stride loop

extern "C" __global__ void kernel_entry(int* A_row_indices, int* A_col_indices, int* permutation_array, int num_rows, int num_cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    // Bounds check
    int start = A_row_indices[row];
    int end = A_row_indices[row + 1];

    for (int j = start; j < end; ++j) {
        // Permute column index
        int original_col = A_col_indices[j];
        int new_col = permutation_array[original_col]; // Removed barrier here

        // Bounds check for shared memory access
        if (new_col >= num_cols) continue;

        A_col_indices[j] = new_col; // Write phase without barrier
    }
}
