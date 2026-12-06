// task: CSR SpMV for float, accumulating into a double output vector for higher precision (mixed precision)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rowPtr: int*, colIdx: int*, values: float*, x: float*, y: double*
// bounds: rowPtr length is n+1, colIdx and values are of size nnz, x is of size n
// launch: gridDim.x * blockDim.x >= n

__device__ void spmv_kernel_entry(const int* rowPtr, const int* colIdx, const float* values,
                                 const float* x, double* y, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Inject WAW data race by removing atomic protection
    for (int i = rowPtr[tid]; i < rowPtr[tid + 1]; ++i) {
        int j = colIdx[i];
        y[j] += static_cast<double>(values[i]) * x[j]; // Non-atomic write instead of atomicAdd
    }
}

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colIdx, const float* values,
                                     const float* x, double* y, int n) {
    spmv_kernel_entry(rowPtr, colIdx, values, x, y, n);
}
