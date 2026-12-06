// task: Update biases using Adam optimizer (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   g_b: global bias array, g_g: global gradient array, b_m: bias momentum array, b_v: bias velocity array, lr: learning rate, beta1: momentum factor, beta2: decay factor, eps: epsilon for numerical stability
// bounds: all arrays are of the same length n, indices are within [0, n-1]
// launch: gridDim.x * blockDim.x should be at least n

extern "C" __global__ void kernel_entry(float* g_b, float* g_g, float* b_m, float* b_v, float lr, float beta1, float beta2, float eps) {
    const int n = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    // Local variables for Adam optimizer
    __shared__ float s_m[256];
    __shared__ float s_v[256];

    int sm_idx = threadIdx.x % 256;
    s_m[sm_idx] = b_m[idx];
    s_v[sm_idx] = b_v[idx];
    __syncthreads();

    // Update momentum and velocity
    s_m[sm_idx] = beta1 * s_m[sm_idx] + (1 - beta1) * g_g[idx];
    s_v[sm_idx] = beta2 * s_v[sm_idx] + (1 - beta2) * g_g[idx] * g_g[idx];

    __syncthreads();

    // Update bias
    float m_hat = s_m[sm_idx] / (1 - powf(beta1, idx + 1));
    float v_hat = s_v[sm_idx] / (1 - powf(beta2, idx + 1));
    g_b[idx] -= lr * m_hat / (sqrtf(v_hat) + eps);

    __syncthreads();

    // Write back to global memory
    b_m[idx] = s_m[sm_idx];
    b_v[idx] = s_v[sm_idx];
}
