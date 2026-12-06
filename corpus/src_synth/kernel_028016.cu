// task: Apply a randomized tremolo effect to `float` audio
// injection_type: safe

#include <cuda_runtime.h>

// args:   audio: input/output audio data, rate: sample rate, intensity: tremolo intensity
// bounds: audio is at least 2 elements long, rate and intensity are positive
// launch: grid stride loop

__device__ float interpolate(float a, float b, float t) {
    return (1.0f - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(float* audio, int len, float rate, float intensity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len - 1) {
        float time = static_cast<float>(idx) / rate;
        float tremolo = sinf(time * 2.0f * 3.14159265358979323846f * intensity);
        audio[idx] = interpolate(audio[idx], audio[idx + 1], tremolo);
    }
}
