// task: Sparse matrix-vector multiplication (y = A*x) for COO format float features.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_ptr, int* col_ind, float* val, float* x, float* y, int num_rows) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_rows) return;

    float acc = 0.0f;
    for (int k = row_ptr[tid]; k <= row_ptr[tid + 1]; ++k) { // Change '<' to '<='
        int j = col_ind[k];
        acc += val[k] * x[j];
    }
    y[tid] = acc;
}
