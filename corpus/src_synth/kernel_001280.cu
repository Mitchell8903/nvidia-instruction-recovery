// task: Batched Matrix-Vector multiplication for LSTM input gate (W_xi * x_t) for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* W_xi, float* x_t, float* output, int batch_size, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batch_size * input_size)) {
        return;
    }

    int row = idx / input_size;
    int col = idx % input_size;

    float result = 0.0f;
    for (int i = 0; i <= input_size; ++i) { // Out-of-bounds read here
        result += W_xi[row * input_size + i] * x_t[i];
    }

    output[idx] = result;
}
