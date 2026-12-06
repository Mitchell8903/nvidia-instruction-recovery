// task: Backward pass for Softmax * V matrix multiplication (gradient for Softmax output) for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float softmax(const float* input, int idx, int size) {
    float max_val = -1e9f;
    for (int i = 0; i < size; ++i) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }

    float sum_exp = 0.0f;
    for (int i = 0; i <= size; ++i) { // Change to <=
        sum_exp += expf(input[i]); // Shift read index by +1
    }

    return expf(input[idx] - max_val) / sum_exp;
}

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, const float* d_V, int batch_size, int input_size, int output_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_size) return;

    long long batch_offset = idx / output_size;
    long long output_idx = idx % output_size;

    float sum_grad = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        int input_idx = i + batch_offset * input_size;
        float grad = d_output[idx] * (d_V[output_idx * input_size + i] - softmax(d_input + batch_offset * input_size, output_idx, input_size));
        sum_grad += grad * d_V[output_idx * input_size + i];
    }

    for (int i = 0; i < input_size; ++i) {
        int input_idx = i + batch_offset * input_size;
        float grad = d_output[idx] * (d_V[output_idx * input_size + i] - softmax(d_input + batch_offset * input_size, output_idx, input_size));
        atomicAdd(&d_output[input_idx], grad);
    }
}
