// task: 2D inverse Db8 DWT column-wise on float data (out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: [in] Pointer to input float data
// bounds: input_data is a 2D array of size width x height, with padding as needed
// launch: Launch with gridDim.x = (width + blockWidth - 1) / blockWidth, blockDim.x = blockWidth

__device__ float db8_dec_5pt(float a, float b, float c, float d, float e) {
    return (a - 0.375f * b + 0.09375f * c - 0.125f * d + 0.0625f * e) / sqrt(1.5);
}

__device__ void db8_dec_col(float* row, int width, int idx) {
    for (int j = width - 4; j >= 0; j -= 4) {
        float a = row[j];
        float b = row[j + 1];
        float c = row[j + 2];
        float d = row[j + 3];
        float e = row[j + 4];

        // Missing __syncthreads() here
        row[j]     = db8_dec_5pt(e, d, c, b, a);
        row[j + 1] = db8_dec_5pt(d, c, b, a, e);
        row[j + 2] = db8_dec_5pt(c, b, a, e, d);
        row[j + 3] = db8_dec_5pt(b, a, e, d, c);
    }
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    for (int i = 0; i < height; ++i) {
        db8_dec_col(input_data + i * width, width, idx);
        output_data[i * width + idx] = input_data[i * width + idx];
    }
}
