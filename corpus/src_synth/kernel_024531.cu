// task: Add bias column (vector of ones) to feature matrix X for float data.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* Y, int numRows, int numCols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numRows) {
        for (int j = 0; j < numCols; ++j) {
            Y[idx * numCols + j] = X[idx * numCols + j];
        }
        Y[idx * numCols + numCols - 1] = 1.0f;
    }
}
