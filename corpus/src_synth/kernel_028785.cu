// task: Raster morphological dilation (binary, 3x3 cross kernel)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_image: pointer to input image data
// bounds: width and height of the input image are multiples of blockDim.x and blockDim.y respectively
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ bool is_inside(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(char* input_image, char* output_image, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) {
        return;
    }

    char result = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (is_inside(idx + dx, idy + dy, width, height)) {
                // Injected WAW race: non-atomic write instead of atomicAdd
                output_image[(idy + dy) * width + (idx + dx)] = input_image[(idy + dy) * width + (idx + dx)];
            }
        }
    }

    output_image[idy * width + idx] = result;
}
