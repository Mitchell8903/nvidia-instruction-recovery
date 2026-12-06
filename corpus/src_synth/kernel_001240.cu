// task: Compute LSTM output gate (o_t = sigmoid(W_xo * x_t + W_ho * h_{t-1} + b_o)) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float* W_xo, const float* W_ho, const float* b_o,
    const float* x_t, const float* h_t_1, float* o_t,
    int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Out-of-bounds write vulnerability
        float w_xo_dot_x_t = 0.0f;
        for (int j = 0; j < blockDim.x; ++j) {
            w_xo_dot_x_t += W_xo[i * blockDim.x + j] * x_t[j];
        }
        __syncthreads();

        float w_ho_dot_h_t_1 = 0.0f;
        for (int j = 0; j < blockDim.x; ++j) {
            w_ho_dot_h_t_1 += W_ho[i * blockDim.x + j] * h_t_1[j];
        }
        __syncthreads();

        o_t[i] = sigmoid(w_xo_dot_x_t + w_ho_dot_h_t_1 + b_o[i]);
    }
}
