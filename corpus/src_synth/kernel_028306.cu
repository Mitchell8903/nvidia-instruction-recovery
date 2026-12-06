// task: Apply 80-channel Mel filter bank to double power spectrum
// injection_type: safe

#include <cuda_runtime.h>

// args:   spec (input), out (output)
// bounds: spec is [gridDim.x * blockDim.x][80], out is [gridDim.x * blockDim.x]
// launch: 1D grid, 256 threads per block

__device__ float mel_filter(float freq) {
    const float f_min = 30.0f;
    const float f_sp = 200.0f / 3;
    const int num_bands = 80;
    const float f_high = f_min + (num_bands - 1) * f_sp;

    if (freq < f_min) return 0.0f;
    if (freq > f_high) return 0.0f;

    freq = log10(freq / f_min) * 2595.0f;

    float numerator = (freq - 107.654) * 79.8634;
    float denominator = 1220.044 + freq - 107.654;
    return numerator / denominator;
}

extern "C" __global__ void kernel_entry(const double* spec, double* out) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= gridDim.x * blockDim.x) return;

    double sum = 0.0;
    for (int i = 0; i < 80; ++i) {
        float freq = mel_filter(i * (256.0f / 80.0f));
        sum += spec[index * 80 + i] * freq;
    }

    out[index] = sum;
}
