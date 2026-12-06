// task: Calculate gradient for multiple linear regression (∂MSE/∂w_j) using float data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y - true labels [n]
//        pred - predicted values [n]
//        w - weights [m]
//        grad - gradient output [m]
// bounds: n > 0, m > 0
// launch: grid-stride loop over all weights, each block processes one weight
extern "C" __global__ void kernel_entry(const float* y, const float* pred, const float* w, float* grad, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || idx < 0) return;

    // Calculate the error for this sample
    float error = y[idx] - pred[idx];

    // Update the gradient for each weight
    grad[0] += error; // WAW race introduced here: multiple threads write to grad[0]
}
