// task: 2D forward Db2 DWT with fused soft thresholding of coefficients (half)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in - input image data, out - output DWT coefficients, threshold - soft threshold value for fusion
// bounds: in/out are 2D arrays of size width x height, threshold is a scalar
// launch: 1D grid with each thread processing one pixel

__device__ float soft_threshold(float coeff, float threshold) {
    return (coeff > threshold) * coeff + (coeff < -threshold) * coeff;
}

extern "C" __global__ void kernel_entry(float* in, float* out, float threshold, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Perform 2D forward DWT and fuse coefficients with soft thresholding
        int idx = y * width + x;
        float LL = in[idx];  // Low-pass coefficient
        float HL = in[idx + width];  // High-pass coefficient along the first dimension
        float LH = in[idx + 1];  // High-pass coefficient along the second dimension
        float HH = in[idx + width + 1];  // High-pass coefficient along both dimensions

        out[idx] = soft_threshold(LL, threshold);
        out[idx + width] = soft_threshold(HL, threshold);
        out[idx + 1] = soft_threshold(LH, threshold);
        out[idx + width + 1] = soft_threshold(HH, threshold);
    }
}
