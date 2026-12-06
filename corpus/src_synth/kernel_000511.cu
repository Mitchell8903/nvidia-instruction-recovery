// task: CSR SpMV with predicate mask for active rows (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values     [N]: Sparse matrix values
//         indices    [NNZ]: Sparse matrix column indices
//         indptr     [N+1]: Sparse matrix row pointers
//         x          [N]: Input vector
//         y          [N]: Output vector
//         mask       [N]: Predicate mask for active rows
// bounds: N > 0, NNZ = indptr[N]
// launch: gridDim.x * blockDim.x >= N

__device__ float spmv_element(float* values, int* indices, int* indptr, float* x, int row) {
    float sum = 0.0f;
    for (int jj = indptr[row]; jj < indptr[row + 1]; ++jj) {
        sum += values[jj] * x[indices[jj]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* values, int* indices, int* indptr, float* x, float* y, char* mask, int N, int NNZ) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    if (mask[row]) {
        y[row] = spmv_element(values, indices, indptr, x, row);
    } else {
        y[row] = 0.0f;
    }

    // Inject out-of-bounds write
    y[row + 1] = -1.0f;  // Access one past the allocated range
}
