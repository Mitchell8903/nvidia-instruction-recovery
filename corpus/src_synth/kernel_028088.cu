// task: Nearest neighbor resampling (int16, upsampling)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputImage: pointer to input image data, outputImage: pointer to output image data, width: width of the image, height: height of the image, scale: upsampling scale factor
// bounds: width > 0, height > 0, scale > 1
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y), blockDim.x = desired block width, blockDim.y = desired block height

extern "C" __global__ void kernel_entry(const short* inputImage, short* outputImage, int width, int height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int scaledX = static_cast<int>(x * scale);
    const int scaledY = static_cast<int>(y * scale);

    const int inputIdx = y * width + x;
    const float u = (scaledX - x) / scale;
    const float v = (scaledY - y) / scale;

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int dy = -1; dy <= 2; ++dy) {
        for (int dx = -1; dx <= 2; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const float weight = (1.0f - abs(u)) * (1.0f - abs(v));
                sum += inputImage[ny * width + nx] * weight;
                weightSum += weight;
            }
        }
    }

    outputImage[inputIdx] = static_cast<short>(sum / weightSum);
}
