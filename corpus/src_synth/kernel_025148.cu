// task: Spectral: Compute elements of the degree matrix from a sparse similarity matrix
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sim_matrix: input sparse similarity matrix in COO format (row, col, value)
// bounds: row and col indices are within [0, n), where n is the number of nodes
// launch: one block per node; grid size is equal to the number of nodes

extern "C" __global__ void kernel_entry(
    const int* sim_matrix_row,
    const int* sim_matrix_col,
    const float* sim_matrix_val,
    int* degree_matrix,
    int n
) {
    const int row = blockIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int i = sim_matrix_row[row]; i < sim_matrix_row[row + 1]; ++i) {
        const int col = sim_matrix_col[i];
        const float val = sim_matrix_val[i];
        sum += val;
        degree_matrix[row] = static_cast<int>(sum); // Removed __syncthreads() here
    }
}
