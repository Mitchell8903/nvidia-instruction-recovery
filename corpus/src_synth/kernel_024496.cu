// task: Compute linear regression predictions (y_pred = Xw) for half data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X - input feature matrix [rows][cols], w - weight vector [cols], y_pred - output prediction array [rows/2]
// bounds: rows and cols are positive integers, X is at least rows x cols in size, w is at least cols in size
// launch: gridDim.x * blockDim.x must be >= rows / 2

extern "C" __global__ void kernel_entry(float* X, float* w, float* y_pred) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < (gridDim.x * blockDim.x) / 2) {
        int cols = gridDim.y * blockDim.y; // Assuming cols fits in a block
        float pred = 0.0f;
        for (int col = 0; col < cols; ++col) {
            pred += X[row * cols + col] * w[col];
        }
        // Removed __syncthreads() to introduce the race condition
        y_pred[row] = pred;
    }
}
