// task: COO SpMV for double using atomic additions (y=A*x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int nnz,
    const int* row_ind,
    const int* col_ind,
    const double* val,
    const double* x,
    double* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nnz) return;

    const int row = row_ind[i];
    const int col = col_ind[i];
    const double v = val[i];

    // Removed __syncthreads()
    atomicAdd(y + row, v * x[col]);
}
