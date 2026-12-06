// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `cudaFuncCachePreferShared` cache config)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dot(int n, const float* x, const float* y) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int nrows, int ncols, const int* rowPtr, const int* colIdx, const float* values, const float* x, float* y) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nrows) return;

    float result = 0.0f;
    for (int i = rowPtr[tid]; i < rowPtr[tid + 1]; ++i) {
        int col = colIdx[i];
        if (col >= ncols) continue;
        result += values[i] * x[col];
    }
    __syncthreads(); // Removed from here
    y[tid] = result;   // Moved to before the write
}
