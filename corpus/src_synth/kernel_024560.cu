// task: Calculate Huber loss for float residuals (L_δ(a)).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float huber_loss(float a, float delta) {
    if (a < -delta) return -delta * (a + delta);
    if (a > delta) return delta * (a - delta);
    return 0.5f * a * a;
}

extern "C" __global__ void kernel_entry(float* residuals, float* losses, int n, float delta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float a = residuals[idx];
    float loss = huber_loss(a, delta);
    losses[idx] = loss;
}
