// task: Fused 3x3 Gaussian blur and contrast adjust `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, sigma: standard deviation for Gaussian blur
// bounds: width > 0, height > 0, sigma > 0
// launch: (width+15)/16 * (height+15)/16, 1

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float gaussian[9] = {
        1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
        2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
        1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f
    };

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += in[ny * width + nx] * gaussian[(i + 1) * 3 + (j + 1)];
            }
        }
    }

    out[y * width + x] = fmaxf(fminf(sum, 255.0f), 0.0f); // Injected WAW race
}
