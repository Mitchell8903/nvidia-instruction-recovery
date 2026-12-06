// task: Separable Gaussian blur horizontal pass `double` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: width of the image, height: height of the image, radius: blur radius
// bounds: width and height must be positive; radius must be a non-negative integer
// launch: grid size (1, 1) with block size (width, 1)

__device__ double gaussian(double x, int radius) {
    return exp(-0.5 * x * x / (radius * radius)) / (radius * sqrt(2 * M_PI));
}

extern "C" __global__ void kernel_entry(double* src, double* dst, int width, int height, int radius) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        double sum = 0.0;
        double weightSum = 0.0;

        for (int i = -radius; i <= radius; ++i) {
            int index = row * width + (col + i);
            if (index >= 0 && index < height * width) {
                double weight = gaussian(i, radius);
                sum += src[index] * weight;
                weightSum += weight;
            }
        }

        dst[row * width + col] = sum / weightSum;
    }
}
