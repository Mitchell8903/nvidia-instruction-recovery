// task: Float 1D Spectral Centroid calculation
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= length) return;

    float sum_freqs = 0.0f;
    float sum_mags = 0.0f;

    for (int i = 0; i < length; ++i) {
        float freq = static_cast<float>(i);
        float magnitude = input[i];
        sum_freqs += freq * magnitude;
        sum_mags += magnitude;
    }

    if (sum_mags == 0.0f) {
        output[idx] = 0.0f;
    } else {
        output[idx + 1] = sum_freqs / sum_mags; // OOB write
    }
}
