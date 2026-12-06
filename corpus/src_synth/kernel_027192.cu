// task: Extract `uint8` watermark from image by analyzing the coefficients of a localized Radon transform.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input image data (char*), w: width of the image, h: height of the image
// bounds: w and h are positive integers
// launch: grid-stride loop, block size should be 32x32
extern "C" __global__ void kernel_entry(char* d_input, int w, int h) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return; // bounds check

    // Example operation: calculate the median of a 3x3 neighborhood
    int sum = 0;
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long nx = x + i;
            long long ny = y + j;

            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                sum += static_cast<int>(d_input[ny * w + nx]);
                count++;
            }
        }
    }

    d_input[y * w + x] = static_cast<char>(sum / count); // update the pixel with median
}
