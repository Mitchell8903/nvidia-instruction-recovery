// task: Compute GRU reset gate (r_t = sigmoid(W_xr * x_t + W_hr * h_{t-1} + b_r)) for half.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* W_xr, const float* W_hr, const float* b_r,
                                        const float* h_prev, float* r_t,
                                        int input_size, int seq_len) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_size * seq_len) return;

    int t = index / input_size;
    int i = index % input_size;

    __shared__ float shared_r[256];
    float x_t = W_xr[i];
    float h_prev_i = h_prev[i];

    // Compute reset gate
    float pre_activation_r = W_hr[i] * h_prev_i + b_r[i];
    float r_t_value = sigmoid(pre_activation_r);

    shared_r[threadIdx.x] = r_t_value;
    __syncthreads();

    // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
    r_t[index] = shared_r[0]; // Multiple threads will write to the same address without coordination
}
