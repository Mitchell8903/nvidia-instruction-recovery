// task: Fused Batched GEMV and bias add for GRU update gate (W_hz * h_{t-1} + b_z) for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   W_hz: pointer to weights matrix, h_prev: pointer to previous hidden state, bias_z: pointer to bias vector, output: pointer to output buffer
// bounds: W_hz is MxN, h_prev is Nx1, bias_z is Mx1, output is Mx1
// launch: blockIdx.x corresponds to batch index, blockDim.x corresponds to the number of rows per thread block

extern "C" __global__ void kernel_entry(float* W_hz, float* h_prev, float* bias_z, float* output) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int M = blockDim.x;

    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < M; ++col) {
            sum += W_hz[row * M + col] * h_prev[col];
        }
        // Missing __syncthreads() barrier
        output[row] = sum + bias_z[row];
    }
}
