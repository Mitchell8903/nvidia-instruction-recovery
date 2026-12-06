// task: Mel-frequency cepstral coefficients (MFCC) feature extraction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input audio signal, output: MFCC coefficients, n_samples: number of samples, sample_rate: sampling rate
// bounds: input must be at least n_samples long, output must have space for 13 MFCC coefficients
// launch: grid-stride loop, one thread per coefficient

extern "C" __global__ void kernel_entry(float* input, float* output, int n_samples, int sample_rate) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 13) return;

    float mfcc = 0.0f;
    for (int i = 0; i < n_samples; ++i) {
        float freq = static_cast<float>(i) * sample_rate / n_samples;
        // Example MFCC computation, replace with actual MFCC formula
        mfcc += input[i] * sin(freq * tid);
    }

    output[tid] = mfcc;  // Remove __syncthreads() here to introduce a raw data race
}
