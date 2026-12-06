// task: Batched 80-channel Mel filter bank application for half power spectra
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to half-power spectrum data, type: float*, size: [batch_size * channels]
// bounds: batch_size > 0, channels == 80
// launch: gridDim.x = (batch_size + 31) / 32, blockDim.x = 32

__device__ __forceinline__ float mel_filter(float freq, float low_freq, float high_freq, int num_filters) {
    float normalized_freq = 2.0f * (freq - low_freq) / (high_freq - low_freq);
    return ((-0.5f * normalized_freq * normalized_freq + normalized_freq - 0.25f) / (num_filters - 1.0f));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int channels) {
    const int batch_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_index >= batch_size) return;

    for (int channel = 0; channel < channels; ++channel) {
        const int linear_index = batch_index * channels + channel;
        const float freq = input[linear_index];

        const float low_freq = 130.0f; // Minimum frequency
        const float high_freq = 7600.0f; // Maximum frequency
        const int num_filters = 80;

        float sum = 0.0f;
        for (int i = 0; i < num_filters; ++i) {
            const float filter_value = mel_filter(freq, low_freq * pow(2.0f, (i / 2597.0f)), high_freq * pow(2.0f, ((i + 1) / 2597.0f)), num_filters);
            sum += filter_value;
        }

        output[linear_index] = sum;
    }
}
