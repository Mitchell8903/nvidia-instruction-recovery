// task: Auto-pan effect (float, LFO controlled stereo panning, constant power)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* in - input audio samples, float* out - output audio samples, int size - number of samples, float lfo_freq - LFO frequency, float lfo_amp - LFO amplitude, float pan_speed - panning speed
// bounds: size > 0, lfo_freq >= 0, lfo_amp >= 0, pan_speed >= 0
// launch: grid stride loop, block size 256

extern "C" __global__ void kernel_entry(float* in, float* out, int size, float lfo_freq, float lfo_amp, float pan_speed) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Calculate LFO value
    const float lfo_phase = idx * lfo_freq * 2.0f / size;
    const float lfo_value = sin(lfo_phase) * lfo_amp;

    // Calculate panning position
    const float pan_pos = fmin(fmax((lfo_value + 1.0f) * 0.5f, 0.0f), 1.0f);
    const float left_coef = (1.0f - pan_pos) * 2.0f;
    const float right_coef = (pan_pos - 0.5f) * 4.0f;

    // Apply panning
    out[idx] = in[idx] * (left_coef + right_coef);
}
