// task: Sobel Y filter `double` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: double*, width: int, height: int, output: double*
// bounds: width and height must be positive
// launch: grid-stride loop over pixels, block size 32x32

__device__ double getPixel(double* img, int w, int h, long long x, long long y) {
    return (x >= 0 && x < w && y >= 0 && y < h) ? img[y * w + x] : 0.0;
}

extern "C" __global__ void kernel_entry(double* input, int width, int height, double* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    double sum = 0.0;
    for (int i = -1; i <= 1; ++i) {
        sum += getPixel(input, width, height, x + i, y - 1) * (-1);
        sum += getPixel(input, width, height, x + i, y + 1) * (1);
    }

    output[y * width + x] = sum; // WAW race: multiple threads write to the same memory address without coordination
}
