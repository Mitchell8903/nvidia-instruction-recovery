// task: Thinning algorithm iteration (second pass) `uint8` in-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: image width, height: image height, step: pitch of image data
// bounds: input and output images have same dimensions and pitch; width and height are positive integers
// launch: grid stride loop over the entire image

__device__ bool isEdgePixel(const unsigned char* __restrict__ input, int width, int height, int x, int y) {
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) return false;
    const unsigned char current = input[y * width + x];
    const unsigned char left = input[y * width + (x - 1)];
    const unsigned char right = input[y * width + (x + 1)];
    const unsigned char up = input[(y - 1) * width + x];
    const unsigned char down = input[(y + 1) * width + x];
    return (current > 0) && ((left == 0 && right > 0) || (left > 0 && right == 0) ||
                            (up == 0 && down > 0) || (up > 0 && down == 0));
}

extern "C" __global__ void kernel_entry(unsigned char* __restrict__ input, unsigned char* __restrict__ output, int width, int height, int step) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    if (!isEdgePixel(input, width, height, x, y)) {
        output[y * step + x] = 0;
    } else {
        output[y * step + x] = input[y * step + x];
    }
}
