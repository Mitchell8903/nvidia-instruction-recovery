// task: Compute linear regression predictions (y_pred = Xw) for double data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X - input features matrix [rows * cols], w - weights vector [cols], y_pred - output predictions [rows]
// bounds: rows > 0, cols > 0
// launch: 1 block per row with blockDim.x >= cols

extern "C" __global__ void kernel_entry(const double* X, const double* w, double* y_pred, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < rows) {
        double pred = 0.0;
        for (int j = 0; j < cols; ++j) {
            pred += X[idx * cols + j] * w[j];
        }
        // Remove or comment out the __syncthreads() to introduce a RAW race
        // __syncthreads();
        y_pred[idx] = pred;
    }
}
