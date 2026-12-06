// task: Calculate L2 penalty for multiple output regression weight matrix (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   outWt: Output regression weight matrix, nRows: Number of rows, nCols: Number of columns
// bounds: nRows > 0, nCols > 0
// launch: gridDim.x * blockDim.x >= nRows * nCols
extern "C" __global__ void kernel_entry(float* outWt, int nRows, int nCols) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx <= static_cast<long long>(nRows * nCols)) {  // Out-of-bounds READ
        float value = outWt[static_cast<int>(globalIdx)];
        outWt[static_cast<int>(globalIdx)] = value * value;  // L2 penalty
    }
}
