// task: Compute LSTM forget gate for half-precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* forget_gate, const char* cell_state, const float* input_weights, const float* recurrent_weights, int batch_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * hidden_size) return;

    long long linear_idx = static_cast<long long>(threadIdx.y) * blockDim.x * hidden_size + idx;

    __shared__ float shared_cell_state[256];
    __shared__ float shared_input_weights[256];
    __shared__ float shared_recurrent_weights[256];

    int cell_idx = idx % hidden_size;
    int batch_offset = idx / hidden_size * hidden_size;

    shared_cell_state[threadIdx.x] = static_cast<float>(cell_state[batch_offset + cell_idx]);
    shared_input_weights[threadIdx.x] = input_weights[linear_idx];
    shared_recurrent_weights[threadIdx.x] = recurrent_weights[linear_idx];

    __syncthreads();

    float sigmoid_value = 1.0f / (1.0f + exp(-shared_cell_state[threadIdx.x] * shared_input_weights[threadIdx.x] - shared_recurrent_weights[threadIdx.x]));

    // Injected WAW data race
    forget_gate[batch_offset + cell_idx] = static_cast<char>(sigmoid_value); // Removed if (threadIdx.x == 0)
}
