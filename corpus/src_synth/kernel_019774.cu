// task: Apply anisotropic Gaussian blur (float, separable convolution).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_data - input image data, float*
//        dst_data - output image data, float*
//        width    - width of the image, int
//        height   - height of the image, int
// bounds: width and height are positive integers
// launch: grid size (height/16+1) x (width/16+1), block size 16x16

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5 * x * x / (sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    // Apply horizontal blur
    float sum_h = 0.0f;
    float weight_sum_h = 0.0f;
    for (int i = -8; i <= 8; ++i) {
        int px = col + i;
        if (px < 0 || px >= width) continue;
        float weight = gaussian(i, 2.0f);
        sum_h += src_data[row * width + px] * weight;
        weight_sum_h += weight;
    }

    // Apply vertical blur
    __syncthreads(); // Missing sync here

    float sum_v = 0.0f;
    float weight_sum_v = 0.0f;
    for (int j = -8; j <= 8; ++j) {
        int py = row + j;
        if (py < 0 || py >= height) continue;
        float weight = gaussian(j, 2.0f);
        sum_v += src_data[py * width + col] * weight;
        weight_sum_v += weight;
    }

    dst_data[row * width + col] = sum_h / weight_sum_h * sum_v / weight_sum_v;
}
