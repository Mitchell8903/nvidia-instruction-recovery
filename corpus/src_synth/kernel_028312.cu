// task: Batched 80-channel Mel filter bank with pre-computed filter weights in global memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data (float*), mel_weights (const float*), output (float*), num_channels (int), num_samples (int)
// bounds: input_data is a 1D array of size num_samples * num_channels, mel_weights is a 1D array of size num_channels * num_channels
// launch: gridDim.x = ceil(num_samples / blockDim.x), blockDim.x = any positive integer
extern "C" __global__ void kernel_entry(float* input_data, const float* mel_weights, float* output, int num_channels, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float result = 0.0f;
    for (int ch = 0; ch < num_channels; ++ch) {
        __shared__ float weights[80];
        if (threadIdx.x == 0) {
            for (int i = 0; i <= num_channels; ++i) { // Out-of-bounds write here
                weights[i] = mel_weights[idx * num_channels + i];
            }
        }
        __syncthreads();

        result += input_data[idx * num_channels + ch] * weights[ch];
    }
    output[idx] = result;
}
