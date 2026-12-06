// task: CSR SpMV using __fma_rn for float precision (y=A*x)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float fma_rn(float a, float b, float c) {
    return a * b + c;
}

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colInd, const float* val, const float* x, float* y, int numRows, int numCols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= numRows) return;

    y[row] = 0.0f;
    for (int j = rowPtr[row]; j < rowPtr[row + 1]; ++j) {
        if (threadIdx.x < numCols) {  // Introduce barrier divergence
            y[row] = fma_rn(val[j], x[colInd[j]], y[row]);
        }
    }
}
