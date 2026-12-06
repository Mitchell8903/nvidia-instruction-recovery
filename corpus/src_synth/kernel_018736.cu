// task: Erosion of a 2D binary image using cross-shaped kernel (plus-sign)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image, output: pointer to output image, width: image width in pixels, height: image height in pixels
// bounds: width and height are positive integers
// launch: 1D grid-stride loop over all pixels

__device__ bool is_inside(int x, int y, int width, int height) {
    return (x >= 0 && x < width) && (y >= 0 && y < height);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    bool result = true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (!(dx == 0 && dy == 0)) { // Skip the center pixel
                int new_x = x + dx;
                int new_y = y + dy;
                if (!is_inside(new_x, new_y, width, height) || input[new_x + new_y * width] == 0) {
                    result = false;
                    break;
                }
            }
        }
        if (!result) break;
    }

    __syncthreads(); // Missing synchronization barrier
    output[idx] = (char)result;
}
