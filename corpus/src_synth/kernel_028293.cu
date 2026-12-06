// task: Fused STFT, 40-channel Mel filter bank, and log compression for float frames
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input audio frames, mel_filter_bank: 40x13 Mel filter bank coefficients, output: STFT and log compressed output
// bounds: input length is a multiple of the frame size, mel_filter_bank is 40x13, output has enough space for STFT results and log compression
// launch: gridDim.x * blockDim.x >= number_of_frames / frame_size

extern "C" __global__ void kernel_entry(float* input, float* mel_filter_bank, float* output) {
    const int frame_size = 256;
    const int num_channels = 40;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / (frame_size / 13)) return; // Adjust for Mel filter bank size

    __shared__ float stft_buffer[256];

    // Perform STFT
    int frame_index = idx * frame_size / 13;
    float real_sum = 0.0f, imag_sum = 0.0f;
    for (int t = 0; t < frame_size; ++t) {
        float angle = 2.0f * M_PI * t * idx / frame_size;
        real_sum += input[frame_index + t] * cos(angle);
        imag_sum -= input[frame_index + t] * sin(angle);
    }
    stft_buffer[idx] = real_sum;

    // Apply Mel filter bank and log compression
    float mel_output = 0.0f;
    for (int c = 0; c < num_channels; ++c) {
        if (idx >= frame_size * c / 13 && idx < frame_size * (c + 1) / 13) {
            mel_output += stft_buffer[c] * mel_filter_bank[idx];
        }
    }
    output[idx] = log(mel_output + 1e-9);
}
