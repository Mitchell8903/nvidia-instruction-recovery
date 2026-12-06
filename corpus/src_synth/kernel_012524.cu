// task: Sparse matrix-vector multiply (BSR, float, y=A*x, mixed precision for block-level products)
// injection_type: war_data_race

// args:   A_val: float*, A_row_ptr: int*, A_col_ind: int*, x: float*, y: float*
// bounds: A is a BSR matrix with dimensions MxN and block size bs, x has length N, y has length M
// launch: gridDim.x = (M + bs - 1) / bs; blockIdx.x = i / bs; threadIdx.x = j

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y) {
    const int bs = 8; // Block size
    const int M = gridDim.x * bs;
    const int N = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float block_vals[bs][bs];
    float sum = 0.0f;

    for (int k = A_row_ptr[blockIdx.x]; k < A_row_ptr[blockIdx.x + 1]; ++k) {
        const int col_ind = A_col_ind[k];
        if (col_ind >= N) break;

        int row_start = k * bs;
        int row_end = min(row_start + bs, M);
        for (int i = row_start; i < row_end; ++i) {
            sum += __ldg(A_val + k * bs * bs + (i % bs) * bs + (N - col_ind - 1));
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    if (threadIdx.x < M) {
        y[threadIdx.x] = sum;
    }
}
