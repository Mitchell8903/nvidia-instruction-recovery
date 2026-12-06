// task: Update Logistic Regression bias with Adam (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* biases, float* g_b, const float* gradients, const int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Adam parameters
    static constexpr float beta1 = 0.9f;
    static constexpr float beta2 = 0.999f;
    static constexpr float epsilon = 1e-8f;
    static constexpr float lr = 0.01f;

    // Local storage for Adam state
    __shared__ float s_m[512];
    __shared__ float s_v[512];

    int tid = threadIdx.x;
    if (tid < n) {
        s_m[tid] = biases[idx] * beta1 + gradients[idx] * (1 - beta1);
        s_v[tid] = biases[idx] * beta2 + gradients[idx] * gradients[idx] * (1 - beta2);
    }
    __syncthreads();

    float m_hat = s_m[tid] / (1 - pow(beta1, blockIdx.x));
    float v_hat = s_v[tid] / (1 - pow(beta2, blockIdx.x));

    biases[idx] -= lr * m_hat / (sqrt(v_hat) + epsilon);
}
