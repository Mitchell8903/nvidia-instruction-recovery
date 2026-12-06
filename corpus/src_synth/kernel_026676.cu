// task: Perform 2D Daubechies D2 wavelet transform on 32x32 float image (1 level, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, float[32*32], output: transformed image data, float[32*32]
// bounds: 0 <= x, y < 32
// launch: gridDim.x * blockDim.x >= 16, gridDim.y * blockDim.y >= 16

__device__ float daubechies_d2_filter(float x) {
    if (x == -0.5f) return 0.41558443722436694f;
    if (x == 0.0f) return 0.8292090515025878f;
    if (x == 0.5f) return 0.41558443722436694f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 32 || y >= 32) return;

    // Apply horizontal filter
    __shared__ float s_row[16];
    s_row[threadIdx.x] = input[y * 32 + x];
    __syncthreads();

    float sum_even = 0.0f, sum_odd = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float val = s_row[i];
        sum_even += daubechies_d2_filter(2 * i - 8);
        sum_odd += daubechies_d2_filter(2 * i - 7);
    }

    // Inject WAW race by removing the conditional check
    output[y * 32 + x] = (sum_even + sum_odd) / 4.0f;

    // Apply vertical filter
    __shared__ float s_col[16];
    s_col[threadIdx.y] = input[y * 32 + x];
    __syncthreads();

    sum_even = 0.0f, sum_odd = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float val = s_col[i];
        sum_even += daubechies_d2_filter(2 * i - 8);
        sum_odd += daubechies_d2_filter(2 * i - 7);
    }

    // Inject WAW race by removing the conditional check
    output[y * 32 + x] = (sum_even + sum_odd) / 4.0f;
}
