// task: Raster 2x2 max pooling (int, downsampling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of integers, width: width of the input, height: height of the input
// bounds: width and height are positive integers
// launch: gridDim.x = (width + 1) / 2, blockDim.x = 2; gridDim.y = (height + 1) / 2, blockDim.y = 2

extern "C" __global__ void kernel_entry(const int* input, int* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    int max_val = -1 << 31; // Initialize to minimum integer value

    for (int i = y * 2; i < y * 2 + 2; ++i) {
        for (int j = x * 2; j < x * 2 + 2; ++j) {
            max_val = max(max_val, input[i * width + j]);
        }
    }

    output[y * width / 2 + x] = max_val;
}
