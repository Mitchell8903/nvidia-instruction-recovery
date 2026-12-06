// task: SpMV for adjacency matrix of a bipartite graph (CSR, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_vals: values of the adjacency matrix (int)
//         A_row_ptr: row pointers of the adjacency matrix (int)
//         A_col_idx: column indices of the adjacency matrix (int)
//         x: input vector (float)
//         y: output vector (float)
// bounds: 0 <= i < num_rows, 0 <= j < num_cols
// launch: gridDim.x * blockDim.x >= num_rows

__device__ float atomic_add(float* addr, float val) {
    int old;
    do {
        old = *addr;
    } while (atomicCAS((int*)addr, __float_as_int(old), __float_as_int(val + old)) != __float_as_int(old));
    return old;
}

extern "C" __global__ void kernel_entry(const int* A_vals, const int* A_row_ptr, const int* A_col_idx, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[row]; j <= A_row_ptr[row + 1]; ++j) { // Change from < to <=
        int col = A_col_idx[j];
        sum += A_vals[j] * x[col]; // Original line
        sum += A_vals[j + 1] * x[col]; // Injected out-of-bounds read
    }
    y[row] = sum;
}
