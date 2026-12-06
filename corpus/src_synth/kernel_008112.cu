// task: Perform morphological Skeletonization (Zhang-Suen algorithm step) on binary image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to binary input image, output: pointer to binary output image, width: image width in pixels, height: image height in pixels
// bounds: width and height are positive integers
// launch: grid-stride loop, 1 block per row, threads per block = width

__device__ bool isSkeletonPixel(char* input, int width, int height, int x, int y) {
    int neighbors = 0;
    if (x > 0 && input[(y * width) + (x - 1)] == 1) neighbors++;
    if (x < width - 1 && input[(y * width) + (x + 1)] == 1) neighbors++;
    if (y > 0 && input[((y - 1) * width) + x] == 1) neighbors++;
    if (y < height - 1 && input[((y + 1) * width) + x] == 1) neighbors++;

    int transitions = 0;
    if ((x > 0 && input[(y * width) + (x - 1)] != input[(y * width) + x]) || (x < width - 1 && input[(y * width) + (x + 1)] != input[(y * width) + x])) transitions++;
    if ((y > 0 && input[((y - 1) * width) + x] != input[(y * width) + x]) || (y < height - 1 && input[((y + 1) * width) + x] != input[(y * width) + x])) transitions++;

    if (neighbors == 1 && (transitions == 1)) return true;
    return false;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = blockIdx.y; y < height; y += gridDim.x * blockDim.x) {
        output[(y * width) + x] = isSkeletonPixel(input, width, height, x, y);
    }
}
