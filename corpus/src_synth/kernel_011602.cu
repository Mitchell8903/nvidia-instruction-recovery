// task: Reduction to find minimum value in a 2D int matrix, excluding specific rows/columns
// injection_type: war_data_race

// args:   data - input 2D int matrix, nrows - number of rows, ncols - number of columns, exclude_rows - row indices to exclude, exclude_cols - column indices to exclude
// bounds: nrows > 0, ncols > 0, exclude_rows and exclude_cols are valid indices for the given matrix dimensions
// launch: gridDim.x = (nrows + blockDim.x - 1) / blockDim.x, gridDim.y = (ncols + blockDim.y - 1) / blockDim.y, block_size_x * block_size_y <= nrows * ncols

extern "C" __global__ void kernel_entry(int* data, int nrows, int ncols, const int* exclude_rows, int num_exclude_rows, const int* exclude_cols, int num_exclude_cols) {
    extern __shared__ int shared_data[];

    long long global_idx = blockIdx.y * blockDim.y * ncols + blockIdx.x * blockDim.x + threadIdx.y * ncols + threadIdx.x;
    long long linear_size = nrows * ncols;

    if (global_idx < linear_size) {
        bool is_excluded_row = false, is_excluded_col = false;
        for (int i = 0; i < num_exclude_rows && !is_excluded_row; ++i) {
            if (exclude_rows[i] == blockIdx.y * blockDim.y + threadIdx.y) {
                is_excluded_row = true;
            }
        }
        for (int j = 0; j < num_exclude_cols && !is_excluded_col; ++j) {
            if (exclude_cols[j] == blockIdx.x * blockDim.x + threadIdx.x) {
                is_excluded_col = true;
            }
        }

        if (!is_excluded_row && !is_excluded_col) {
            shared_data[threadIdx.y * blockDim.x + threadIdx.x] = data[global_idx];
        } else {
            shared_data[threadIdx.y * blockDim.x + threadIdx.x] = INT_MAX;
        }
    } else {
        shared_data[threadIdx.y * blockDim.x + threadIdx.x] = INT_MAX;
    }

    // Removed __syncthreads() here to introduce WAR race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.y * blockDim.x + threadIdx.x] = min(shared_data[threadIdx.y * blockDim.x + threadIdx.x], shared_data[threadIdx.y * blockDim.x + threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0 && blockIdx.y * blockDim.y + threadIdx.y < nrows) {
        data[blockIdx.y * blockDim.y + threadIdx.y] = shared_data[threadIdx.y];
    }
}
