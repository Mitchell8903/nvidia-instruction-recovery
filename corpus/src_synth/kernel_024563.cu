// task: Compute derivative of Pinball Loss for float data.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float pinball_loss_derivative(float y_true, float y_pred, float k) {
    if (y_pred >= y_true) {
        return 1.0f;
    } else {
        return -1.0f + (y_pred - y_true) / k;
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ y_true, float* __restrict__ y_pred, float* __restrict__ loss_deriv, int n, float k) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injection: Change < to <=
        loss_deriv[idx] = pinball_loss_derivative(y_true[idx], y_pred[idx], k);
    }
}
