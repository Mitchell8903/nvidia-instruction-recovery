// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `cudaFuncCachePreferEqual` cache config)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int N, int* rowPtr, int* colIdx, float* val, float* x, float* y) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= N) return;

    float sum = 0.0f;
    for (int j = rowPtr[i]; j <= rowPtr[i + 1]; ++j) { // Change '<' to '<='
        int k = colIdx[j];
        sum += val[j] * x[k];
    }

    y[i] = sum;
}
