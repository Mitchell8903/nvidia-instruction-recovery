// task: Extract `float` watermark from image by analyzing discrete Fourier coefficients magnitude.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputImage: pointer to the input image data, width: image width, height: image height, outputWatermark: pointer to store the extracted watermark
// bounds: width and height must be powers of two, inputImage and outputWatermark must be allocated with enough memory
// launch: grid stride loop for 2D blocks

extern "C" __global__ void kernel_entry(float* inputImage, float* outputWatermark, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y <= height) { // Intentional out-of-bounds read
        long long idx = y * static_cast<long long>(width) + x;
        outputWatermark[idx] = inputImage[idx];
    }
}
