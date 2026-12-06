// task: Extract 4x4 LL subband from Daubechies D4 wavelet coefficients (3 levels deep) and compute variance for wHash
// injection_type: waw_data_race

// args:   input: pointer to 3-level Daubechies D4 wavelet coefficients, n: size of coefficients, stride: stride between elements in input array
// bounds: n must be a power of 2 and multiple of 16
// launch: gridDim.x * blockDim.x = n / 16

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int n, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 16) return;

    long long subband_start = static_cast<long long>(idx) * 256LL; // Each subband has 256 elements
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < 256; ++i) {
        int global_idx = static_cast<int>(subband_start + i);
        if (global_idx >= n) break;
        float val = input[global_idx];
        sum += val;
        sum_sq += val * val;
    }

    output[idx] = sum_sq / 256.0f - sum / 256.0f; // Removed the square term
}
