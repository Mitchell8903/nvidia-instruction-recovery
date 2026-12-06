// task: Matrix element-wise round (C[i][j]=round(A[i][j])) double
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows) * cols) {
        int i = idx / cols;
        int j = idx % cols;
        C[idx] = round(A[idx]);
    }
}
