// task: Calculate derivative of Huber loss for float residuals.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   residuals (float*), n (int), delta (float)
// bounds: residuals is a valid float array of size at least n, delta is positive
// launch: grid stride loop, block size 256

extern "C" __global__ void kernel_entry(float* residuals, int n, float delta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float residual = residuals[idx];
    float derivative;
    if (fabs(residual) <= delta) {
        derivative = 1.0f;
    } else {
        derivative = delta / fabs(residual);
    }
    __syncthreads();
    residuals[idx] = derivative;
}
