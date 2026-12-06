// task: Fused MFCC and Delta computation for 13 float coefficients
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   audio_data: input audio data (float), length: number of samples (int)
// bounds: length >= 0
// launch: gridDim.x * blockDim.x >= length, blockDim.x > 0

__device__ float compute_delta(float a, float b, float c) {
    return ((-a + 3*b - c)) / 2;
}

extern "C" __global__ void kernel_entry(const float* audio_data, int length, float* mfcc_out, float* delta_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < length) {
        // MFCC computation
        float mfcc = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            int n_idx = static_cast<int>(idx + i);
            if (n_idx >= 0 && n_idx < length) {
                mfcc += audio_data[n_idx];
            }
        }
        mfcc_out[idx] = mfcc / 5.0f;

        // Delta computation
        float delta = compute_delta(audio_data[static_cast<int>(idx - 2)], 
                                  audio_data[static_cast<int>(idx - 1)],
                                  audio_data[static_cast<int>(idx)]);
        delta_out[idx] = delta;
    }
}
