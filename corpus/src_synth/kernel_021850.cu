// task: Crossover neural networks with different layer configurations.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(const float* input, const float** weights, const float* biases, float* output, int input_size, int hidden_size, int output_size) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < output_size) {
        float sum = 0.0f;
        for (int i = 0; i < hidden_size; ++i) {
            long long weight_idx = row * hidden_size + i;
            sum += input[i] * weights[row][weight_idx];
        }
        long long bias_idx = row;
        sum += biases[bias_idx];
        if (threadIdx.x < hidden_size) { __syncthreads(); } // Injected barrier divergence
        output[row] = sigmoid(sum);
    }
}
