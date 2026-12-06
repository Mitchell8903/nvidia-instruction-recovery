// task: Compute intra prediction mode 6 (diagonal up-right, 8x8 block)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, width: image width, height: image height
// bounds: width and height are multiples of 8
// launch: gridDim.x = (width + 7) / 8, gridDim.y = (height + 7) / 8, blockDim.x = 8, blockDim.y = 8

extern "C" __global__ void kernel_entry(char* in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long index = y * width + x;
    char above = x > 0 ? in[index - width] : 0;
    char left = y > 0 ? in[index - 1] : 0;
    char above_left = x > 0 && y > 0 ? in[index - width - 1] : 0;

    // Diagonal up-right prediction mode
    char predicted_value = (above + left + above_left) / 3;

    // Introduce out-of-bounds write
    in[index + 1] = predicted_value;  // Shifted index by +1
}
