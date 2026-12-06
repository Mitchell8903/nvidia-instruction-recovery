// task: Compute zero-crossing rate for a float audio frame
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   audio_frame: input array of audio samples (float), num_samples: number of audio samples in the frame
// bounds: num_samples > 0, audio_frame is not null
// launch: grid-stride loop with block size >= 32

__device__ int count_zero_crossings(float* audio_frame, int num_samples) {
    int zero_crossings = 0;
    for (int i = 1; i < num_samples; ++i) {
        if ((audio_frame[i] > 0.0f && audio_frame[i - 1] <= 0.0f) ||
            (audio_frame[i] <= 0.0f && audio_frame[i - 1] > 0.0f)) {
            zero_crossings++;
        }
    }
    return zero_crossings;
}

extern "C" __global__ void kernel_entry(float* audio_frame, int num_samples, float* output) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_samples) {
        return;
    }

    int zero_crossings = count_zero_crossings(audio_frame, num_samples);
    
    if (threadIdx.x == 0) {
        output[blockIdx.x] = static_cast<float>(zero_crossings);
    }
}
