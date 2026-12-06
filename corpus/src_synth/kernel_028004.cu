// task: Wah-wah filter (float, LFO-swept bandpass filter with adjustable resonance)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float pointer to the input signal
// bounds: input is a valid pointer with at least 1 element
// launch: grid size should be equal to block size, multiple of sample count

extern "C" __global__ void kernel_entry(float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float lfo_phase = 0.0f; // Assume LFO phase is precomputed and shared across all threads
    float resonance = 1.0f; // Assume resonance value is precomputed and shared across all threads

    const int sample_count = blockDim.x * gridDim.x;
    const float pi = 3.14159265358979323846f;

    // Grid-stride loop for the entire input signal
    for (int i = idx; i < sample_count; i += blockDim.x * gridDim.x) {
        // Calculate LFO frequency and phase increment
        float lfo_freq = 10.0f + sin(lfo_phase) * 5.0f;
        lfo_phase += 2.0f * pi * lfo_freq / sample_count;

        // Apply bandpass filter with adjustable resonance
        float prev_sample = i > 0 ? input[i - 1] : 0.0f;
        float next_sample = i < sample_count - 1 ? input[i + 1] : 0.0f;
        input[i] = (input[i] - prev_sample) * resonance + input[i];
    }
}
