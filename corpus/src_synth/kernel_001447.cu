// task: Fused matrix-vector multiplication for LSTM input gate with shared memory for x_t (float32).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_t: Pointer to input vector, type=float32; W_i: Pointer to weight matrix for input gate, type=float32; b_i: Pointer to bias vector for input gate, type=float32; h_tm1: Pointer to previous hidden state, type=float32
// bounds: 0 <= i < num_elements; x_t[0:num_elements], W_i[0:num_elements*num_units], b_i[0:num_units], h_tm1[0:num_units]
// launch: grid stride loop over i with block size matching num_units

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* x_t, const float* W_i, const float* b_i, const float* h_tm1, float* output, int num_units) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_units) return;

    __shared__ float s_x_t[256];
    __shared__ float s_W_i[256 * 4]; // Assuming 4 units for simplicity

    s_x_t[threadIdx.x] = x_t[i];
    s_W_i[threadIdx.x + blockIdx.x * blockDim.x * 4] = W_i[i];
    s_W_i[threadIdx.x + blockIdx.x * blockDim.x * 4 + num_units] = W_i[i + num_units];
    s_W_i[threadIdx.x + blockIdx.x * blockDim.x * 4 + 2 * num_units] = W_i[i + 2 * num_units];
    s_W_i[threadIdx.x + blockIdx.x * blockDim.x * 4 + 3 * num_units] = W_i[i + 3 * num_units];

    // Missing __syncthreads() here introduces the WAR data race
    // sum += b_i[i]; should come before the barrier

    float sum = 0.0f;
    for (int j = 0; j < 4; ++j) {
        sum += s_W_i[threadIdx.x + blockIdx.x * blockDim.x * 4 + j] * h_tm1[j];
    }
    sum += b_i[i];

    __syncthreads(); // This barrier should be here to avoid race

    output[i] = sigmoid(sum);
}
