// task: Perform `float` 8x8 DCT and quantize coefficients for compression and watermark embedding.
// injection_type: waw_data_race

// args:   src (input float array), dst (output float array)
// bounds: src is at least gridDim.x * blockDim.x * 64 elements, dst is at least gridDim.x * blockDim.x * 64 elements
// launch: gridDim.x and blockDim.x must be powers of two

#include <cuda_runtime.h>

__device__ __forceinline__ float dct(float x, int n) {
    const float pi = 3.141592653589793f;
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        sum += cos(pi * (2 * x + 1) * k / 16);
    }
    return sum * sqrt(2.0f / 16);
}

__device__ __forceinline__ float quantize(float value, int Q) {
    return round(value / Q) * Q;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int Q) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = idx * 64;

    // Load DCT input block
    float dct_input[8][8] = {0};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int src_idx = offset + i * 8 + j;
            dct_input[i][j] = src[src_idx];
        }
    }

    // Perform DCT
    float dct_output[8][8] = {0};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            dct_output[i][j] = dct(dct_input[j][i], i);
        }
    }

    // Quantize coefficients
    float quantized_output[8][8] = {0};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            quantized_output[i][j] = quantize(dct_output[j][i], Q);
        }
    }

    // Store result
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int dst_idx = offset + i * 8 + j;
            dst[dst_idx] += quantized_output[j][i];  // Injected WAW data race
        }
    }
}
