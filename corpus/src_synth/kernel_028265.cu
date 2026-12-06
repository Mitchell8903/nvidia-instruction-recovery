// task: Apply 20-channel triangular Mel filter bank to float power spectrum
// injection_type: waw_data_race

// args:   pspec[] - input power spectrum, mel_filter_bank[] - Mel filter bank coefficients, output[] - filtered output
// bounds: pspec is float[n_channels], mel_filter_bank is float[mel_bins * n_channels], output is float[mel_bins]
// launch: gridDim.x = 1, blockDim.x = n_channels

extern "C" __global__ void kernel_entry(float* pspec, float* mel_filter_bank, float* output) {
    const int n_channels = blockDim.x;
    const int mel_bins = sizeof(mel_filter_bank) / (n_channels * sizeof(float));
    
    // Shared memory for the power spectrum
    extern __shared__ float s_pspec[];
    int idx = threadIdx.x;
    if (idx < n_channels) {
        s_pspec[idx] = pspec[idx];
    }
    __syncthreads();

    // Apply Mel filter bank to the power spectrum
    float sum = 0.0f;
    for (int bin = 0; bin < mel_bins; ++bin) {
        int coeff_offset = bin * n_channels;
        float mel_filter_value = mel_filter_bank[coeff_offset + idx];
        if (idx == 0 || idx == n_channels - 1) {
            mel_filter_value *= s_pspec[idx];
        } else {
            // Interpolate between adjacent filter values
            float weight_left = (s_pspec[idx] - s_pspec[idx - 1]) / (s_pspec[idx + 1] - s_pspec[idx - 1]);
            float weight_right = 1.0f - weight_left;
            mel_filter_value *= weight_left * s_pspec[idx - 1] + weight_right * s_pspec[idx + 1];
        }
        sum += mel_filter_value;
    }

    // Write the result to global memory
    output[blockIdx.x] = sum;  // Removed the conditional write
}
