// task: Confocal Microscopy reconstruction, float, deconvolution using Wiener filter (frequency domain)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputImage (float*): Input image data in frequency domain, size: width * height
//         outputImage (float*): Output image data, size: width * height
//         kernelSize (int): Size of the Wiener filter kernel
//         sigma (float): Standard deviation of the noise
// bounds: width and height must be multiples of 32 for grid-stride loops
// launch: blockDim.x = 32, blockDim.y = 16, gridDim.x = (width + 31) / 32, gridDim.y = (height + 15) / 16

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height, int kernelSize, float sigma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        float numerator = 0.0f;
        float denominator = 0.0f;

        for (int ky = -kernelSize / 2; ky <= kernelSize / 2; ++ky) {
            for (int kx = -kernelSize / 2; kx <= kernelSize / 2; ++kx) {
                int i = x + kx;
                int j = y + ky;

                if (i >= 0 && i < width && j >= 0 && j < height) {
                    long long kernelIdx = j * width + i;
                    float h = inputImage[kernelIdx];
                    __syncthreads(); // Move this barrier before the write
                    numerator += h * h;
                    denominator += h;
                }
            }
        }

        float estimate = numerator / (denominator + sigma * sigma);
        outputImage[idx] = inputImage[idx] * estimate;
    }
}
