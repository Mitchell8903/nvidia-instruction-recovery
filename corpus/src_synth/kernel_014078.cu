// task: Float 1D Auto-Tune/Pitch Correction (frequency shifting)
// injection_type: oob_write

// args:   input_data: input array of floats, output_data: output array of floats, freq_shift: frequency shift in Hz, sample_rate: sample rate in Hz, num_samples: number of samples
// bounds: input_data and output_data must have at least num_samples elements; freq_shift and sample_rate are valid floating-point numbers
// launch: gridDim.x * blockDim.x >= num_samples

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float freq_shift, float sample_rate, int num_samples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        float current_time = static_cast<float>(idx) / sample_rate;
        float shifted_freq = freq_shift / sample_rate;
        float new_time = current_time - shifted_freq;
        int new_idx = static_cast<int>(new_time * sample_rate);
        
        // Introduce out-of-bounds write
        output_data[idx + 1] = input_data[new_idx]; // Shifted index by +1
        
        if (new_idx >= 0 && new_idx < num_samples) {
            output_data[idx] = input_data[new_idx];
        } else {
            output_data[idx] = 0.0f; // Zero-padding for out-of-bounds
        }
    }
}
