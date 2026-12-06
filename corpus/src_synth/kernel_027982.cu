// task: Ducking effect (float, reduce background audio based on foreground RMS)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_audio: input audio buffer (float*), len: number of samples (int), threshold: ducking threshold (float), gain: ducking gain (float)
// bounds: src_audio is valid for [0, len)
// launch: grid-stride loop over audio samples
extern "C" __global__ void kernel_entry(float* src_audio, int len, float threshold, float gain) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        float rms = 0.0f;
        for (int i = 0; i < len; ++i) {
            rms += src_audio[i] * src_audio[i];
        }
        rms = sqrt(rms / len);
        if (rms > threshold) {
            // Injected WAW data race
            src_audio[0] *= gain;
        }
    }
}
