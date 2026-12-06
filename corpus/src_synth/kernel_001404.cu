// task: Backward pass for Fused affine transform and Tanh (float32).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, // number of elements in input and output
    int C // number of channels
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = idx * C + c;
        // Removed __syncthreads()
        sum += weight[input_idx] * input[input_idx];
    }
    // Removed __syncthreads()
    output[idx] = tanh(sum + bias[idx]);
}
