// task: Sparse matrix-vector multiply (CSR, float, y=A*x, where x values are `int8_t`)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void sparse_matvec(const int* rowPtr, const int* colIdx, const float* val, const int8_t* x, float* y, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float sum = 0.0f;
    for (int i = rowPtr[tid]; i < rowPtr[tid + 1]; ++i) {
        sum += val[i] * x[colIdx[i]];
    }
    y[tid] = sum;
}

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colIdx, const float* val, const int8_t* x, float* y, int N) {
    sparse_matvec(rowPtr, colIdx, val, x, y, N);
}
