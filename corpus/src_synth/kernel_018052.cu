// task: Compute Difference of Gaussians (DoG) for two scales (half, texture memory)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,  // input image data
    float* output,       // output DoG result
    int width,           // width of the input image
    int height           // height of the input image
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float center = input[y * width + x];
    float halfScale = 0.0f;
    float fullScale = 0.0f;

    // Simulate Gaussian blurring for half scale
    for (int i = -1; i <= 2; ++i) {  // Change from <= 1 to <= 2
        for (int j = -1; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= width || ny >= height) continue;
            halfScale += input[ny * width + nx];
        }
    }

    // Simulate Gaussian blurring for full scale
    for (int i = -2; i <= 3; ++i) {  // Change from <= 2 to <= 3
        for (int j = -2; j <= 3; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= width || ny >= height) continue;
            fullScale += input[ny * width + nx];
        }
    }

    // Compute DoG
    output[y * width + x] = center - halfScale / 4.0f - fullScale / 16.0f;
}
