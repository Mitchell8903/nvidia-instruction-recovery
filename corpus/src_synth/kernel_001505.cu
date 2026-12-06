// task: Compute delta weights for low-rank update in RNN training for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   delta_weights (output), input (input), hidden_state (input), learning_rate (input)
// bounds: delta_weights, input, and hidden_state must be of equal size; learning_rate is a scalar
// launch: gridDim.x * blockDim.x >= input_size

__device__ float calculate_delta_weight(float x, float y) {
    return x * y;
}

extern "C" __global__ void kernel_entry(float* delta_weights, const float* input, const float* hidden_state, float learning_rate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= blockDim.x * gridDim.x) return;

    float value = calculate_delta_weight(input[idx], hidden_state[idx]);
    // Removed __syncthreads()
    delta_weights[idx] = value * learning_rate;  // Potential WAR race here
}
