// task: Additive synthesis (float, sum 8 sine waves, shared memory for partials)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   freq1-freq8: frequencies of the sine waves in Hz, phase: initial phase in radians, amplitude: amplitude of each wave, count: number of samples to generate
// bounds: freq1-freq8 > 0, phase >= 0, amplitude > 0, count > 0
// launch: grid-stride loop with blockDim.x = 128

__device__ float sin_wave(float freq, float phase, int sample) {
    return __sinf(freq * sample + phase);
}

extern "C" __global__ void kernel_entry(const float* freqs, const float* phases, const float* amplitudes, float* output, int count, float dt) {
    extern __shared__ float partials[];

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;

    for (int i = 0; i < 8; ++i) {
        partials[i] = amplitudes[i] * sin_wave(freqs[i], phases[i], index);
    }
    // Removed __syncthreads()

    float result = 0.0f;
    for (int i = 0; i < 8; ++i) {
        result += partials[i];
    }

    output[index] = result;
}
