// task: Apply 80-channel triangular Mel filter bank to half power spectrum
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pspec: input power spectrum of size [half_size], mel_filter_bank: precomputed mel filter bank of size [num_filters, half_size]
// bounds: pspec and mel_filter_bank are valid arrays of the specified sizes
// launch: (num_blocks, 1, 1) with block.x = half_size

extern "C" __global__ void kernel_entry(float* pspec, float* mel_filter_bank, float* output, int num_filters, int half_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= half_size) return;

    float sum = 0.0f;
    for (int i = 0; i < num_filters; ++i) {
        sum += pspec[idx] * mel_filter_bank[i * half_size + idx];
    }
    // Removed __syncthreads()
    output[idx] = sum / num_filters;
}
