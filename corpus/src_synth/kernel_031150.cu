// task: Seismic attribute classification using pre-trained Neural Network (small MLP), single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

#define INPUT_SIZE 256
#define HIDDEN_SIZE 128
#define OUTPUT_SIZE 10
#define BATCH_SIZE 32

extern "C" __global__ void kernel_entry(float* input, float* weights_ih, float* biases_h, 
                                       float* weights_ho, float* biases_o, float* output) {
    __shared__ float hidden[HIDDEN_SIZE];
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= BATCH_SIZE) return;

    // Initialize hidden layer
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        hidden[j] = biases_h[j];
    }
    __syncthreads();

    // Compute hidden layer activations
    float sum_ih = 0.0f;
    for (int i = 0; i < INPUT_SIZE; ++i) {
        sum_ih += input[batch_idx * INPUT_SIZE + i] * weights_ih[i * HIDDEN_SIZE];
    }

    #pragma unroll
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        hidden[j] += sum_ih;
    }
    __syncthreads();

    // Apply activation function (ReLU)
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        if (hidden[j] < 0.0f) {
            hidden[j] = 0.0f;
        }
    }
    __syncthreads();

    // Initialize output layer
    float sum_ho = 0.0f;
    for (int j = 0; j < HIDDEN_SIZE; ++j) {
        sum_ho += hidden[j] * weights_ho[j];
    }

    #pragma unroll
    for (int k = 0; k < OUTPUT_SIZE; ++k) {
        output[batch_idx * OUTPUT_SIZE + k] = biases_o[k] + sum_ho;
    }
}
