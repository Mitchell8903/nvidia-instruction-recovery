// task: Harris corner detection (float, 5x5 window, structure tensor)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_data: input image data
// bounds: width and height are at least 6
// launch: gridDim.x * blockDim.x >= width - 4, gridDim.y * blockDim.y >= height - 4
extern "C" __global__ void kernel_entry(float* img_data, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > width - 5 || y > height - 5) return;

    __shared__ float s_img[6][6];
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            s_img[i + 2][j + 2] = img_data[(y + i) * width + x + j]; // Shift index by +1
        }
    }
    __syncthreads();

    float sum_xx = 0.0f;
    float sum_yy = 0.0f;
    float sum_xy = 0.0f;

    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            float val = s_img[i + 2][j + 2];
            sum_xx += val * val;
            sum_yy += val * val;
            sum_xy += val * s_img[i + 2][j + 1];
        }
    }

    __syncthreads();

    float det = sum_xx * sum_yy - sum_xy * sum_xy;
    float trace = sum_xx + sum_yy;

    output[y * width + x] = det / trace;
}
