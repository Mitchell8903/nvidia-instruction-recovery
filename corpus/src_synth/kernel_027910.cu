// task: Batched 2nd order IIR filter for multiple `float` audio channels
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input audio data, num_channels: int - Number of audio channels, sample_rate: int - Sample rate, cutoff_frequency: float - Cutoff frequency in Hz, gain: float - Filter gain
// bounds: input is not null, num_channels > 0, sample_rate > 0, 0 < cutoff_frequency < sample_rate / 2, gain >= 0
// launch: One block per channel with one thread per sample

extern "C" __global__ void kernel_entry(float* input, int num_channels, int sample_rate, float cutoff_frequency, float gain) {
    const int channel = blockIdx.x;
    if (channel >= num_channels) return;

    __shared__ float b0, a1, z1;

    // Initialize shared memory
    b0 = 1.0f + gain * cos(2 * M_PI * cutoff_frequency / sample_rate);
    a1 = -1.0f;
    z1 = 0.0f;
    __syncthreads();

    float* channel_data = input + channel * sample_rate;

    // Grid-stride loop
    for (long long i = threadIdx.x; i < sample_rate; i += blockDim.x) {
        const float x = channel_data[i];
        const float y = z1 + a1 * x;
        z1 = b0 * x - y;
        channel_data[i] = z1;  // Injected WAW race by removing atomic write and if guard
    }
}
