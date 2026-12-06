// task: Fused 8x8 IDCT, Dequantization, and Inverse Zig-zag scan (int to float, linear input)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - quantized 8x8 block of integers, dequantization_factors - float factors for dequantization, output_data - output float array
// bounds: input_data is a pointer to an 8x8 block of integers, dequantization_factors is a pointer to 64 floats, output_data is a pointer to 64 floats
// launch: gridDim.x * blockDim.x must be at least 1

extern "C" __global__ void kernel_entry(int* input_data, float* dequantization_factors, float* output_data) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 64) return;

    int x = idx % 8;
    int y = idx / 8;

    // Dequantize
    float value = input_data[y * 8 + x] * dequantization_factors[idx];

    // IDCT
    static const float idct_table[8][8] = {
        {1.0f, 1.387039f, 0.590637f, -0.214072f, -0.214072f, 0.590637f, 1.387039f, 1.0f},
        {1.387039f, 0.0f, -1.175570f, -0.542598f, 0.542598f, -1.175570f, 0.0f, 1.387039f},
        {0.590637f, -1.175570f, 0.0f, 1.175570f, 1.175570f, 0.0f, -1.175570f, 0.590637f},
        {-0.214072f, -0.542598f, 1.175570f, 0.0f, 0.0f, -1.175570f, -0.542598f, -0.214072f},
        {-0.214072f, 0.542598f, 1.175570f, 0.0f, 0.0f, 1.175570f, -0.542598f, -0.214072f},
        {0.590637f, 1.175570f, 0.0f, -1.175570f, -1.175570f, 0.0f, 1.175570f, 0.590637f},
        {1.387039f, 0.0f, -1.175570f, -0.542598f, 0.542598f, -1.175570f, 0.0f, 1.387039f},
        {1.0f, 1.387039f, 0.590637f, -0.214072f, -0.214072f, 0.590637f, 1.387039f, 1.0f}
    };

    float sum = 0.0f;
    for (int kx = 0; kx < 8; ++kx) {
        for (int ky = 0; ky < 8; ++ky) {
            int id = ky * 8 + kx;
            if (id < idx) continue; // Divergent thread condition
            sum += value * idct_table[ky][kx] * dequantization_factors[id];
        }
    }

    // Inverse Zig-zag scan
    static const int zigzag[64] = {
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 60, 61, 52, 45, 38, 31,
        39, 46, 53, 62, 63, 54, 47, 48
    };

    int zigzag_idx = zigzag[idx];
    output_data[zigzag_idx] = sum;
}
