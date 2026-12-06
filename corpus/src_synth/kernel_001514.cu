// task: Update momentum buffers for Adam optimizer for float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* v, float* m, const float* g, const float* lr, const float* beta1, const float* beta2, const float* eps, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __shared__ float s_v[512];
    __shared__ float s_m[512];

    s_v[threadIdx.x] = v[i];
    s_m[threadIdx.x] = m[i];
    __syncthreads();

    float g_i = g[i];
    float lr_i = lr[i];
    float beta1_i = beta1[i];
    float beta2_i = beta2[i];
    float eps_i = eps[i];

    float v_new = s_v[threadIdx.x] * beta2_i + (g_i * g_i) * (1 - beta2_i);
    float m_new = s_m[threadIdx.x] * beta1_i + g_i * (1 - beta1_i);

    s_v[threadIdx.x] = v_new;
    s_m[threadIdx.x] = m_new;

    __syncthreads();

    v[i] = s_v[threadIdx.x];
    m[i] = s_m[threadIdx.x];
}
