// task: CSR SpMV for float, row-per-thread strategy
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dotProduct(const float* x, const float* y, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int numRows, const int* rowPtr, const int* colInd, const float* val, const float* vec, float* res) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < numRows) {
        int start = rowPtr[row];
        int end = rowPtr[row + 1];
        res[row] = dotProduct(&val[start], &vec[colInd[start]], end - start);
    }
}
