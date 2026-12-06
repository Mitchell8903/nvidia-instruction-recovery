// task: Compute LSTM forget gate gradients (d_f_t, d_W_xf, d_W_hf, d_b_f) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

__device__ void compute_d_f_t_and_gradients(
    const float* __restrict__ d_y_prev,
    const float* __restrict__ y_t,
    const float* __restrict__ W_xf,
    const float* __restrict__ W_hf,
    const float* __restrict__ b_f,
    float* __restrict__ d_f_t,
    float* __restrict__ d_W_xf,
    float* __restrict__ d_W_hf,
    float* __restrict__ d_b_f,
    int t, int n) {
    
    // Bounds checks
    if (t < 0 || t >= n) return;
    
    // Shared memory for the forget gate
    __shared__ float sh_d_y_prev[128];
    __shared__ float sh_y_t[128];
    __shared__ float sh_W_xf[128];
    __shared__ float sh_W_hf[128];
    __shared__ float sh_b_f[128];
    
    // Load data into shared memory
    int idx = threadIdx.x;
    if (idx < n) {
        sh_d_y_prev[idx] = d_y_prev[idx];
        sh_y_t[idx] = y_t[idx];
        for (int i = 0; i < n; ++i) {
            sh_W_xf[idx * n + i] = W_xf[idx * n + i];
            sh_W_hf[i * n + idx] = W_hf[i * n + idx];
        }
    }
    __syncthreads();
    
    // Compute the forget gate gradient
    float f_t = sigmoid(sh_b_f[0]);
    d_f_t[idx] = sh_d_y_prev[idx] * (1.0f - f_t) * f_t; // Remove atomicAdd
    
    // Update gradients
    for (int i = 0; i < n; ++i) {
        d_W_xf[i * n + idx] += d_f_t[idx] * sh_y_t[idx]; // Remove atomicExch
        d_W_hf[idx * n + i] += d_f_t[idx] * sh_d_y_prev[idx]; // Remove atomicCAS
    }
    d_b_f[0] += d_f_t[idx]; // Remove atomicAdd
    
}

extern "C" __global__ void kernel_entry(
    const float* d_y_prev,
    const float* y_t,
    const float* W_xf,
    const float* W_hf,
    const float* b_f,
    float* d_f_t,
    float* d_W_xf,
    float* d_W_hf,
    float* d_b_f,
    int t, int n) {
    
    compute_d_f_t_and_gradients(d_y_prev, y_t, W_xf, W_hf, b_f, d_f_t, d_W_xf, d_W_hf, d_b_f, t, n);
}
