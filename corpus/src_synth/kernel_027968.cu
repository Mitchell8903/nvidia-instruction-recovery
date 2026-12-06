// task: Modulated delay (flanger effect, float, LFO for delay time, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input signal, lfo: low-frequency oscillator values, output: output signal
// bounds: input and output have the same size, lfo has at least as many elements as input
// launch: grid-stride loop over input elements

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(float* input, float* lfo, float* output, int size, float depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float delay = lfo[idx] * depth;
    float frac = modf(delay, &delay);
    long long intDelay = static_cast<long long>(delay);

    // Bounds check for input array
    if (intDelay < 0 || intDelay >= size - idx) return;

    // Interpolate between neighboring samples
    float sample1 = input[(idx + intDelay) % size];
    float sample2 = input[(idx + intDelay + 1) % size]; // Shifted index by +1
    float modulatedSample = interpolate(sample1, sample2, frac);

    output[idx] = modulatedSample;
}
