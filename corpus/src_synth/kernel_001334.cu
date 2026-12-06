// task: Forward pass for a single layer Bi-RNN (backward direction) for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* hidden_states, float* input_data, float* weights, float* biases, float* output, int batch_size, int seq_len, int hidden_dim) {
    long long t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < seq_len) {
        for (int b = 0; b < batch_size; ++b) {
            long long idx = b * seq_len + t;
            float output_t = biases[0];
            for (int d = 0; d < hidden_dim; ++d) {
                output_t += weights[d] * input_data[idx * hidden_dim + d];
            }
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            output[idx] = output_t;
        }
    }
}
