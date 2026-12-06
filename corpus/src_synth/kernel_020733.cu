// task: Sigmoid gradient computation (dL/dx = dL/dy * y * (1-y))
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input values, y - sigmoid outputs, dL_dy - gradients w.r.t. y, dL_dx - output gradients w.r.t. x
// bounds: x and y have the same dimensions, dL_dy has the same dimensions as y, dL_dx has the same dimensions as x
// launch: 1D grid, each thread computes one element of dL_dx

__device__ float sigmoid(float y) {
    return 1.0f / (1.0f + exp(-y));
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, const float* dL_dy, float* dL_dx, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sig_y = sigmoid(y[idx]);
    dL_dx[idx] = dL_dy[idx] * sig_y * (1.0f - sig_y);
}
