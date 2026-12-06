// task: BSR SpMV for Nx1 blocks (effectively CSC with padded columns) (float)
// injection_type: divergent_thread

// args:   A: float*, x: float*, y: float*, row_ptr: int*, col_ind: int*, num_cols: int, block_size: int
// bounds: A is padded to a multiple of block_size in each column
// launch: blockDim.x = blockDim.y = block_size

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int* row_ptr, int* col_ind, int num_cols, int block_size) {
    extern __shared__ float shared_A[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int local_col_id = threadIdx.y;

    if (row >= blockDim.x * gridDim.x || local_col_id >= num_cols) return;

    // Load A into shared memory
    int global_row_start = row_ptr[local_col_id];
    int global_row_end = row_ptr[local_col_id + 1];

    for (int i = global_row_start; i < global_row_end; ++i) {
        if (col_ind[i] == row) {
            shared_A[threadIdx.x * num_cols + local_col_id] = A[i];
        } else {
            shared_A[threadIdx.x * num_cols + local_col_id] = 0.0f;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) __syncthreads();

    // Perform matrix-vector multiplication
    float sum = 0.0f;
    for (int i = global_row_start; i < global_row_end; ++i) {
        if (col_ind[i] == row) {
            sum += shared_A[threadIdx.x * num_cols + local_col_id] * x[col_ind[i]];
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) __syncthreads();

    // Write result to y
    if (row < blockDim.x * gridDim.x) {
        atomicAdd(&y[row], sum);
    }
}
