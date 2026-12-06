// task: Sparse Matrix-Vector Multiplication (SPMV) COO format
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rowPtr, int* colInd, float* val, float* x, float* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float sum = 0.0f;
    for (long long j = rowPtr[i]; j < rowPtr[i + 1]; ++j) {
        sum += val[j] * x[colInd[j]];
    }
    y[i + 1] = sum; // Injected out-of-bounds write
}
