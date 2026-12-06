// task: Fused 80-channel Mel filter bank and log compression for half
// injection_type: safe

#include <cuda_runtime.h>

// args:   mel_filter_bank: (in) 80-channel Mel filter bank coefficients, float*
//         input_data:      (in) Input audio data, short*
//         output_data:     (out) Output log-compressed Mel features, float*
//         num_samples:     (in) Number of samples in the input audio data, int
// bounds: mel_filter_bank is 80x128, input_data has num_samples elements
// launch: grid-stride loop over output_data elements

extern "C" __global__ void kernel_entry(const float* mel_filter_bank, const short* input_data, float* output_data, int num_samples) {
    const int channel_size = 128;
    const int sample_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample_index >= num_samples) return;

    float sum = 0.0f;
    for (int i = 0; i < channel_size; ++i) {
        long long mel_index = ((long long)i) * num_samples + sample_index;
        if (mel_index < 80 * num_samples) {
            float value = input_data[mel_index] / 32768.0f;
            sum += value * value * mel_filter_bank[i];
        }
    }

    __syncthreads();

    output_data[sample_index] = log1pf(sum);
}
