// task: Perform Bilinear image interpolation for float image (downsampling)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputImage: float* - Pointer to the input image data
//         outputImage: float* - Pointer to the output image data
//         inputWidth: int - Width of the input image in pixels
//         inputHeight: int - Height of the input image in pixels
//         outputWidth: int - Width of the output image in pixels
//         outputHeight: int - Height of the output image in pixels
// bounds: 0 <= x < outputWidth and 0 <= y < outputHeight
// launch: (outputWidth + 31) / 32 * (outputHeight + 31) / 32, 32, 32

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int inputWidth, int inputHeight, int outputWidth, int outputHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outputWidth || y >= outputHeight) return;

    const float sx = static_cast<float>(x) / (outputWidth - 1) * (inputWidth - 1);
    const float sy = static_cast<float>(y) / (outputHeight - 1) * (inputHeight - 1);

    const int ix0 = static_cast<int>(sx);
    const int iy0 = static_cast<int>(sy);
    const int ix1 = min(ix0 + 1, inputWidth); // Shifted by +1
    const int iy1 = min(iy0 + 1, inputHeight - 1);

    const float dx = sx - ix0;
    const float dy = sy - iy0;

    outputImage[y * outputWidth + x] = 
        (1.0f - dx) * ((1.0f - dy) * inputImage[iy0 * inputWidth + ix0] + dy * inputImage[(iy0 + 1) * inputWidth + ix0]) +
                    dx * ((1.0f - dy) * inputImage[iy0 * inputWidth + ix1] + dy * inputImage[(iy0 + 1) * inputWidth + ix1]);
}
