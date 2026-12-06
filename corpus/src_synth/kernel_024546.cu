// task: Apply Adam optimizer update for float weights and moments.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return value > max ? max : (value < min ? min : value);
}

extern "C" __global__ void kernel_entry(
    float* g_weights,
    float* g_moments1,
    float* g_moments2,
    const float* g_grads,
    const float* g_lr,  // learning rate
    const float* g_beta1, // beta1 for Adam
    const float* g_beta2, // beta2 for Adam
    const float* g_epsilon, // epsilon for numerical stability
    int num_elements) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __shared__ float s_weights[1024];
    __shared__ float s_moments1[1024];
    __shared__ float s_moments2[1024];

    s_weights[threadIdx.x] = g_weights[idx];
    s_moments1[threadIdx.x] = g_moments1[idx];
    s_moments2[threadIdx.x] = g_moments2[idx];
    
    __syncthreads();

    float grad = g_grads[idx];
    float beta1 = *g_beta1;
    float beta2 = *g_beta2;
    float lr = *g_lr;
    float epsilon = *g_epsilon;

    s_moments1[threadIdx.x] = beta1 * s_moments1[threadIdx.x] + (1 - beta1) * grad;  // out-of-bounds write
    s_moments2[threadIdx.x] = beta2 * s_moments2[threadIdx.x] + (1 - beta2) * grad * grad;

    __syncthreads();

    float m_hat = s_moments1[threadIdx.x] / (1.0f - pow(beta1, idx + 1));
    float v_hat = s_moments2[threadIdx.x] / (1.0f - pow(beta2, idx + 1));

    float new_weight = s_weights[threadIdx.x] - lr * m_hat / (sqrt(v_hat) + epsilon);

    __syncthreads();

    g_weights[idx] = clamp(new_weight, -1.0f, 1.0f);
}
