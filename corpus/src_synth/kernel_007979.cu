// task: Apply 3x3 High-pass filter to float image
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image, width: image width, height: image height
// bounds: src points to valid memory, width and height are positive
// launch: 1D grid-stride loop

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float kernel[9] = {-1.0f, -1.0f, -1.0f,
                             -1.0f,  8.0f, -1.0f,
                             -1.0f, -1.0f, -1.0f};

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int nx = x + i - 1;
            const int ny = y + j - 1;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += src[ny * width + nx] * kernel[i * 3 + j];
            }
        }
    }

    // Removed __syncthreads()
    dst[y * width + x] = sum;
}
