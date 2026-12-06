// task: Update a PRM roadmap by adding new obstacle information (sparse matrix zeroing).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_obstacles: pointer to obstacle matrix in device memory, row-major order
// bounds: gridDim.x * blockDim.x >= number of rows, gridDim.y * blockDim.y >= number of columns
// launch: 2D launch with at least one block per row

__device__ void zero_sparse_row(char* d_obstacles, long long num_cols, int row_idx) {
    for (long long col_idx = 0; col_idx < num_cols; ++col_idx) {
        d_obstacles[row_idx * num_cols + col_idx] = 0;
    }
}

extern "C" __global__ void kernel_entry(char* d_obstacles, long long num_rows, long long num_cols) {
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= num_rows) return;

    zero_sparse_row(d_obstacles, num_cols, row_idx);
}
