// task: Batched 80-channel Mel filter bank, using double precision for accumulation (half input)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input data (double*), num_samples: Number of samples (int), num_channels: Number of channels (int), filter_bank: Pointer to Mel filter bank (double*), output: Pointer to output buffer (double*)
// bounds: num_samples >= 0, num_channels == 80
// launch: grid stride loop, block size multiple of 16

__device__ double calculate_mel_filter(double input, double filter) {
    return input * filter;
}

extern "C" __global__ void kernel_entry(const double* input, int num_samples, const double* filter_bank, double* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_samples * 80) return;

    double sum = 0.0;
    for (int channel = 0; channel < 80; ++channel) {
        int filter_index = channel * num_samples + index / 16;
        if (filter_index >= num_samples * 4) continue; // Bounds check for Mel filter bank
        double filtered_value = calculate_mel_filter(input[index], filter_bank[filter_index]);
        sum += filtered_value;
    }
    output[index] = sum; // Removed __syncthreads() here to introduce WAR race
}
