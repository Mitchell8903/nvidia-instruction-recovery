// task: Update trajectory points using gradient descent step (float, in-place).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - input/output position array, grad - input gradient array, lr - learning rate scalar
// bounds: pos and grad are of same size, non-empty
// launch: grid-stride loop over all elements in pos

__device__ float clamp(float value, float min, float max) {
    return fmaxf(fminf(value, max), min);
}

extern "C" __global__ void kernel_entry(float* pos, const float* grad, float lr, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Load position and gradient
    float p = pos[idx];
    float g = grad[idx];

    // Update position with gradient descent step
    p -= lr * g;

    // Store the updated position back
    pos[idx] = p; // Missing __syncthreads() here

    // Clamp the updated position to prevent overflow/underflow
    p = clamp(p, -1.0e9f, 1.0e9f);
}
