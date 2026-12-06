// task: Apply 80-channel Mel filter bank to half magnitude spectrum
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mag_spec_ptr: pointer to magnitude spectrum in float32 format, mel_filter_bank_ptr: pointer to Mel filter bank in float32 format, output_ptr: pointer to output array in float32 format
// bounds: mag_spec_ptr points to an array of size [n_freqs], mel_filter_bank_ptr points to a 2D array of size [80][n_freqs], output_ptr points to an array of size [80]
// launch: gridDim.x * blockDim.x should be >= n_freqs

extern "C" __global__ void kernel_entry(float* mag_spec_ptr, float* mel_filter_bank_ptr, float* output_ptr) {
    long long n_freqs = 1024; // Assuming 1024 frequency bins for the magnitude spectrum
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_freqs) {
        float sum = mag_spec_ptr[idx] > 0.0f ? mag_spec_ptr[idx] * mel_filter_bank_ptr[blockIdx.x * n_freqs + idx] : 0.0f;
        output_ptr[blockIdx.x] += sum; // Non-atomic write instead of atomicAdd
    }
}
