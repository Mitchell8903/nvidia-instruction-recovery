// task: Generate FM synthesis with 2 modulators (float)
// injection_type: oob_write

// args:   out: output buffer, float*
// bounds: out is at least gridDim.x * blockDim.x elements
// launch: 1D launch

extern "C" __global__ void kernel_entry(float* out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // FM synthesis with 2 modulators
    const float carrier_freq = 440.0f; // Carrier frequency in Hz
    const float modulator1_freq = 60.0f; // Modulator 1 frequency in Hz
    const float modulator2_freq = 80.0f; // Modulator 2 frequency in Hz
    const float modulation_index = 5.0f; // Modulation index

    float time = idx / 44100.0f; // Time in seconds (assuming 44100 samples per second)
    float modulator1_signal = sin(2 * M_PI * modulator1_freq * time);
    float modulator2_signal = sin(2 * M_PI * modulator2_freq * time);
    float total_modulation = modulation_index * (modulator1_signal + modulator2_signal);
    float final_frequency = carrier_freq + total_modulation;
    float sample = sin(2 * M_PI * final_frequency * time);

    out[idx + 1] = sample; // Out-of-bounds write vulnerability
}
