// task: Convert uchar4 image to float, applying denormalization
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputImage: input image in uchar4 format, outputImage: output image in float format, width: width of the image, height: height of the image
// bounds: width and height are non-negative integers
// launch: 1D grid with block size (width/32) * (height/32), where width and height are multiples of 32

extern "C" __global__ void kernel_entry(uchar4* inputImage, float* outputImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    uchar4 pixel = inputImage[idx];  // Original line

    outputImage[idx] = float(pixel.x) / 255.0f;  // Original line
}
