// task: Calculate residuals (y_true - y_pred) for double data.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   y_true - pointer to true values, y_pred - pointer to predicted values, residuals - output pointer for residuals
// bounds: y_true and y_pred must be at least as long as length, residuals must have space for at least length elements
// launch: 1D grid with each block processing a segment of the data

extern "C" __global__ void kernel_entry(double* y_true, double* y_pred, double* residuals, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= length) { // Out-of-bounds write introduced here
        residuals[idx] = y_true[idx] - y_pred[idx];
    }
}
