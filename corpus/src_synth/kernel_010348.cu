// task: Binomial tree (Leisen-Reimer) factors calculation (u, d, p) (float).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculate_u(float S, float dt, float sigma) {
    return S * (exp(sigma * sqrtf(2 * dt)));
}

__device__ float calculate_d(float S, float dt, float sigma) {
    return S / (exp(sigma * sqrtf(2 * dt)));
}

__device__ float calculate_p(float u, float d, float risk_free_rate, float dt) {
    float denominator = u - d;
    if (denominator == 0.0f) {
        return 0.5f; // Avoid division by zero
    }
    return (exp(risk_free_rate * dt) - d) / denominator;
}

extern "C" __global__ void kernel_entry(float* S, float* u_arr, float* d_arr, float* p_arr, int N, float dt, float sigma, float risk_free_rate) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float S_val = S[idx];
    u_arr[idx] = calculate_u(S_val, dt, sigma);
    d_arr[idx] = calculate_d(S_val, dt, sigma);
    p_arr[idx] = calculate_p(u_arr[idx], d_arr[idx], risk_free_rate, dt);
}
