// task: Vibrato effect (float, pitch modulation, sine LFO, using linear interpolation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input signal, out: output signal, pitch: pitch modulation depth, freq: LFO frequency, sample_rate: audio sample rate
// bounds: -1 <= pitch <= 1, 0 <= freq <= sample_rate / 2, sample_rate > 0
// launch: grid-stride loop, block size any

__device__ float sine(float x) {
    return __sinf(x);
}

extern "C" __global__ void kernel_entry(float* in, float* out, float pitch, float freq, int sample_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        int pos = static_cast<int>(idx);
        float lfo_phase = 2.0f * M_PI * freq * idx / sample_rate;
        float modulated_pos = pos * (1.0f + pitch * sine(lfo_phase));
        if (modulated_pos >= 0 && modulated_pos < sample_rate) {
            out[pos] = in[static_cast<int>(modulated_pos)];
        } else {
            out[pos] = 0.0f;
        }
    }
}
