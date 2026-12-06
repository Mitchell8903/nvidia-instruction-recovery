// task: Calculate LSTM cell state candidate using `__ldg` for bias terms (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ weights,
    const float* __restrict__ inputs,
    const float* __restrict__ biases,
    float* __restrict__ cell_state,
    int n, int d
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // if (index >= n) return;  // Removed bounds check

    float input_val = inputs[index];
    float weight_val = weights[index];
    float bias_val = __ldg(&biases[index]);

    cell_state[index] = tanhf(input_val * weight_val + bias_val);
    cell_state[index + 1] = tanhf(input_val * weight_val + bias_val);  // Out-of-bounds write
}
