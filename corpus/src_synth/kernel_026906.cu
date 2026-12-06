// task: Perform 8x8 DCT on `float` blocks and embed watermark into middle frequencies.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input data block (8x8 float)
// bounds: input is a valid 8x8 block of floats
// launch: gridDim.x = gridDim.y = blockDim.x = blockDim.y = 1

__device__ void dct2D(float* block) {
    // DCT coefficients for an 8x8 block
    float c0 = 1.0 / sqrt(8.0);
    float cc = sqrt(2.0 / 8.0);

    float a[64];
    __shared__ float s[64];

    long long i, j;
    for (i = 0; i < 8; ++i) {
        for (j = 0; j < 8; ++j) {
            a[i * 8 + j] = block[i * 8 + j];
        }
    }

    __syncthreads();

    for (i = 0; i < 8; ++i) {
        for (j = 0; j < 8; ++j) {
            float sum_even = 0.0;
            float sum_odd = 0.0;
            for (long long k = 0; k < 4; ++k) {
                sum_even += a[i * 8 + (2 * k)] * cos((2 * k + 1) * (j + 0.5) * M_PI / 16);
                sum_odd += a[i * 8 + (2 * k + 1)] * cos((2 * k + 2) * (j + 0.5) * M_PI / 16);
            }
            s[i * 8 + j] = c0 * a[i * 8 + 4] + cc * (sum_even - sum_odd);
        }
    }

    __syncthreads();

    for (i = 0; i < 8; ++i) {
        for (j = 0; j < 8; ++j) {
            float sum_even = 0.0;
            float sum_odd = 0.0;
            for (long long k = 0; k < 4; ++k) {
                sum_even += s[(2 * k + 1) * 8 + j] * cos((2 * k + 1) * (i + 0.5) * M_PI / 16);
                sum_odd += s[(2 * k + 2) * 8 + j] * cos((2 * k + 2) * (i + 0.5) * M_PI / 16);
            }
            block[i * 8 + j] = c0 * s[4 * 8 + j] + cc * (sum_even - sum_odd);
        }
    }
}

__device__ void embedWatermark(float* block, float* watermark) {
    int mid_row = 3;
    int mid_col = 3;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            block[(mid_row + i) * 8 + (mid_col + j)] += watermark[i * 4 + j] * 0.1;
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* watermark) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 64) {
        float block[64];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                block[i * 8 + j] = input[idx * 64 + i * 8 + j];
            }
        }

        dct2D(block);
        embedWatermark(block, watermark);

        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                output[idx * 64 + i * 8 + j] = block[i * 8 + j]; // Non-atomic write
            }
        }
    }
}
