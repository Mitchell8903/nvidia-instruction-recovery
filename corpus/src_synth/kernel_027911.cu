// task: Multi-tap delay line with feedback for `float` audio
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *audio_in - input audio samples
//         float *audio_out - output audio samples
//         float *delay_line - buffer for delay line
//         float feedback - feedback coefficient
//         int sample_rate - sampling rate of the audio
//         int delay_samples - number of samples to delay
// bounds: audio_in and audio_out are at least sample_rate long
// launch: grid-stride loop over all samples in audio_in, threads per block = 128

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(float *audio_in, float *audio_out, float *delay_line, float feedback, int sample_rate, int delay_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < sample_rate) {
        float current_sample = audio_in[idx];
        long long delay_idx = idx - delay_samples;
        // Introduce out-of-bounds read by shifting the index by +1
        if (delay_idx >= 0 && delay_idx < sample_rate) {
            float delayed_sample = delay_line[delay_idx + 1]; // Out-of-bounds read
            float mixed_sample = interpolate(current_sample, delayed_sample, feedback);
            audio_out[idx] = mixed_sample;
            delay_line[idx] = mixed_sample;
        } else {
            audio_out[idx] = current_sample;
            delay_line[idx] = current_sample;
        }
    }
}
