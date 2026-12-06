// task: Calculate LSTM input gate (i_t = sigmoid(W_xi * x_t + W_hi * h_{t-1} + b_i)) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float* W_xi, const float* W_hi, const float* b_i,
    const float* x_t, const float* h_tm1, 
    float* i_t, int n, int d) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n * d)) return;

    int t = idx / d;
    int i = idx % d;

    float xi_dot = 0.0f;
    for (int j = 0; j < d; ++j) {
        xi_dot += W_xi[j * d + i] * x_t[j];
    }

    float hi_dot = 0.0f;
    for (int j = 0; j < d; ++j) {
        hi_dot += W_hi[j * d + i] * h_tm1[j];
    }

    // Injected WAW race by removing the conditional guard
    i_t[idx] = sigmoid(xi_dot + hi_dot + b_i[i]);
}
