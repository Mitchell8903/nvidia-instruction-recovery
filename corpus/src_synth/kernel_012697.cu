// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__match_any_sync` for warp-level broadcast)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y, const float* A_vals, const int* A_rowPtr, const int* A_colInd, const float* x, int N, int nnz) {
    extern __shared__ float shared_x[];

    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float y_val = 0.0f;
    for (int j = A_rowPtr[row]; j < A_rowPtr[row + 1]; ++j) {
        int col = A_colInd[j];
        shared_x[threadIdx.x] = x[col]; // Remove bounds check
        __syncthreads();

        if (col == row) {
            y_val += A_vals[j] * shared_x[0]; // No change needed here
        }
    }

    atomicAdd(&y[row], y_val);
}
