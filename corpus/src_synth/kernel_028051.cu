// task: Generate a sine sweep (float, frequency changes over time)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f0 - start frequency in Hz
//         f1 - end frequency in Hz
//         duration - total duration in seconds
//         out - output buffer to store sine wave
// bounds: 0 <= f0, f1 <= 20000 Hz
// launch: gridDim.x * blockDim.x >= duration * sample_rate

__device__ float freq_to_samples(float frequency, int sample_rate) {
    return frequency * sample_rate;
}

extern "C" __global__ void kernel_entry(float f0, float f1, float duration, float out[], int sample_rate) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= duration * sample_rate) return;

    float start_samples = freq_to_samples(f0, sample_rate);
    float end_samples = freq_to_samples(f1, sample_rate);

    float t = static_cast<float>(index) / sample_rate;
    float frequency = start_samples + (end_samples - start_samples) * t;

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    out[index] = sinf(2.0f * M_PI * frequency * t);
}
