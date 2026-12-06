// task: Compute Difference of Gaussians (DoG) for two scales (float32)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img: input image, scale1: first Gaussian scale, scale2: second Gaussian scale, width: image width, height: image height
// bounds: img is a valid pointer to device memory of size width*height floats. scale1 and scale2 are positive floats.
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

extern "C" __global__ void kernel_entry(float* img, float scale1, float scale2, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;

    float sum1 = 0.0f, sum2 = 0.0f;

    // Gaussian kernel
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            long long nx = x + i;
            long long ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float weight1 = expf(-(i * i + j * j) / (2.0f * scale1 * scale1));
                float weight2 = expf(-(i * i + j * j) / (2.0f * scale2 * scale2));
                sum1 += img[ny * width + nx] * weight1;
                sum2 += img[ny * width + nx] * weight2;
            }
        }
    }

    // Removed __syncthreads() here

    if (x < width && y < height) {
        img[idx] = sum1 - sum2;
    }
}
