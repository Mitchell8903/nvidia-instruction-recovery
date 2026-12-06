// task: Image sharpening using unsharp mask (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(
    const float* inputImage,
    float* outputImage,
    int width,
    int height,
    float sharpenFactor
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    int centerX = width / 2;
    int centerY = height / 2;
    float kernel[9] = {-1.0f, -1.0f, -1.0f,
                         -1.0f, 8.0f, -1.0f,
                         -1.0f, -1.0f, -1.0f};

    float sum = 0.0f;
    for (int i = -1; i <= 2; ++i) { // Change loop upper-bound to 2
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                continue;
            }
            sum += kernel[(i+1)*3 + (j+1)] * inputImage[ny * width + nx];
        }
    }

    outputImage[y * width + x] = clamp(sum, -1.0f * sharpenFactor, 1.0f * sharpenFactor);
}
