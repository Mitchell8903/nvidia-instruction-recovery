// task: Simulate `double` frequency domain filtering attack on watermarked image.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputImage: pointer to input image data (char*), watermarkData: pointer to watermark data (float*), outputImage: pointer to output image data (char*), width: image width (int), height: image height (int)
// bounds: inputImage and outputImage must be at least width * height bytes long, watermarkData must be at least min(width, height) * 2 elements long
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(char* inputImage, float* watermarkData, char* outputImage, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;

    // Read pixel value from input image
    char pixelValue = inputImage[idx];

    // Apply watermark frequency domain filtering
    float realPart = 0.5f * (pixelValue + 128);
    float imagPart = 0.5f * (pixelValue - 128);

    // Read corresponding watermark data
    float* watermarks = &watermarkData[min(x, y) * 2];
    realPart += watermarks[0];
    imagPart += watermarks[1];

    // Convert back to pixel value
    char filteredPixel = (char)(realPart + 128);

    // Write filtered pixel value to output image
    outputImage[idx] = filteredPixel;
}
