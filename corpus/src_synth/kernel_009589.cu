// task: Apply a de-noising autoencoder to MS spectra (float, batched inference, matrix multiply)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input spectra data, [batch_size][spec_len]
//        out_data - output de-noised data, [batch_size][spec_len]
//        weights - encoder-decoder weights, [spec_len][hidden_size], [hidden_size][spec_len]
// bounds: batch_size > 0, spec_len > 0, hidden_size > 0
// launch: gridDim.x * blockDim.x == batch_size

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, float* weights) {
    int batch_idx = blockIdx.x;
    long long spec_idx = threadIdx.x;

    if (batch_idx >= gridDim.x || spec_idx >= blockDim.x) return;

    float input_value = in_data[batch_idx * blockDim.x + spec_idx];
    float hidden_value = 0.0f;

    for (int i = 0; i < blockDim.x; ++i) {
        hidden_value += weights[spec_idx * blockDim.x + i] * input_value;
    }

    __syncthreads();

    for (int j = 0; j < blockDim.x; ++j) {
        out_data[batch_idx * blockDim.x + j] = weights[j * blockDim.x + spec_idx] * hidden_value;
    }
}
