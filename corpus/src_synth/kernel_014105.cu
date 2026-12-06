// task: Float 1D Mel-Frequency Cepstral Coefficients (MFCC) (delta and delta-delta computation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input audio data, mel_filterbanks: float** - Mel filterbank coefficients, output: float* - MFCC coefficients, delta_output: float* - Delta MFCC coefficients, delta_delta_output: float* - Delta-delta MFCC coefficients, num_samples: int - Number of samples in the input, num_filters: int - Number of mel filters
// bounds: num_samples > 0, num_filters > 0
// launch: grid-stride loop over num_samples

extern "C" __global__ void kernel_entry(float* input, float** mel_filterbanks, float* output, float* delta_output, float* delta_delta_output, int num_samples, int num_filters) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Compute MFCC coefficients
    float sum = 0.0f;
    for (int i = 0; i < num_filters; ++i) {
        sum += input[idx] * mel_filterbanks[i][idx];
    }
    output[idx] = sum;

    // Swap the read and write of delta_output[idx]
    if (idx > 1 && idx < num_samples - 2) {
        float temp = delta_output[idx + 1];
        delta_delta_output[idx] = temp - 2.0f * delta_output[idx] + delta_output[idx - 1];
    } else {
        delta_delta_output[idx] = 0.0f;
    }

    // Compute Delta MFCC coefficients
    if (idx > 0 && idx < num_samples - 1) {
        delta_output[idx] = output[idx + 1] - 2.0f * output[idx] + output[idx - 1];
    } else {
        delta_output[idx] = 0.0f;
    }
}
