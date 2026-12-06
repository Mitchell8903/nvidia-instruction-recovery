// task: CSR SpMV using __shfl_down_sync for partial sums (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A_val, int* A_colind, int* A_rowptr, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_rowptr[gridDim.x]) return;

    float sum = 0.0f;
    for (int j = A_rowptr[row]; j < A_rowptr[row + 1]; ++j) {
        sum += A_val[j] * x[A_colind[j]];
    }
    y[row] = sum;
}
