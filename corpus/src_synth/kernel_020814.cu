// task: Layer Normalization backward pass (gradient calculation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dx (output gradients), dy (input gradients), x (inputs), gamma (scaling factor), beta (offset), mean (computed mean), var (computed variance), epsilon (small constant for numerical stability)
// bounds: dx, dy, x, gamma, beta are of size N
// launch: gridDim.x * blockDim.x should be at least N

__device__ float div_and_sqrt(float a, float b) {
    return a / sqrtf(b + 1e-6);
}

extern "C" __global__ void kernel_entry(
    float* dx,
    const float* dy,
    const float* x,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    int N
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float gi = dy[idx];
    float v_i = 1 / sqrtf(var[idx] + 1e-6);
    dx[idx] = gamma[idx] * v_i * (gi - mean[idx] * v_i);

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
}
