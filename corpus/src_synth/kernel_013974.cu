// task: Float 1D Constant Q Transform (CQT) (frequency-domain filtering)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: Input time-domain signal
// bounds: input_length is positive and known at compile-time.
// launch: Grid size should be at least ceil(input_length / blockDim.x).
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int input_length) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_length) return;

    // Constants for CQT calculation
    const int num_octaves = 10;
    const int bins_per_octave = 48;
    const float fmin = 32.70; // MIDI note A0 frequency

    // Frequency bin center calculation
    float freq_bin_center = fmin * expf(logf(2.0f) * index / (input_length - 1));
    float step_size = freq_bin_center;

    // Apply CQT filter
    for (int octave = 0; octave < num_octaves; ++octave) {
        float freq = freq_bin_center / powf(2.0f, octave);
        output_data[index * num_octaves + octave] = expf(-0.5f * powf((freq - freq_bin_center) / step_size, 2));
    }
}
