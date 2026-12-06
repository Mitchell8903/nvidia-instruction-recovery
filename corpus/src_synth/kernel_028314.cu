// task: Apply 80-channel Bark filter bank to half power spectrum
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float* - input power spectrum of size [257]
// bounds: input is always of size 257
// launch: grid stride loop over channels, one block per channel

__device__ float bark_filter(float freq) {
    const float b0 = 13.1f;
    const float f0 = 640.0f;
    return b0 * log10(freq / f0 + 1);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int num_channels) {
    const int channel = blockIdx.x;
    if (channel >= num_channels) {
        return;
    }

    const int half_size = 257 / 2;
    const int idx = threadIdx.x + blockDim.x * blockIdx.x;

    if (idx <= half_size) { // Change from < to <=
        output[idx] = input[idx] * bark_filter(bark_filter(idx)); // No change here
    }
}
