// task: 5x5 Dilation on binary `int` image using global memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: image width, height: image height
// bounds: input and output images must be at least 5x5 pixels in size
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int center = input[y * width + x];
        bool dilated = false;

        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                const int nx = x + dx;
                const int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    dilated |= input[ny * width + nx] != 0;
                }
            }
        }

        // Removed __syncthreads() to introduce the race
        output[y * width + x] = dilated ? 1 : 0;
    }
}
