// task: Compute Sobel X gradient for 16-bit unsigned integer (ushort) image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: input is width*height ushort elements; output is width*height float elements
// launch: 1D grid with number of threads equal to the width

__device__ __forceinline__ float sobel_x_filter(const ushort* input, int x, int y, int width) {
    const short kernel[3][3] = { { -1, 0, 1 }, { -2, 0, 2 }, { -1, 0, 1 } };
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            // Remove bounds guard
            sum += kernel[i+1][j+1] * static_cast<float>(input[ny * width + nx]);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const ushort* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; ++y) {
        output[y * width + x] = sobel_x_filter(input, x, y, width);
    }
}
