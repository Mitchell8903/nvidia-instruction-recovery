// task: Calculate filtering decision flags for deblocking (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, int8_t*
// bounds: width and height of the input image
// launch: 2D grid-stride loop, (width+15)/16 x (height+15)/16

__device__ bool check_edge(int8_t* input, int width, int height, int x, int y) {
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) return true;
    return false;
}

__device__ int8_t get_pixel(int8_t* input, int width, int height, int x, int y) {
    if (x < 0 || x >= width || y < 0 || y >= height) return 0; // Bounds check
    return input[y * width + x];
}

extern "C" __global__ void kernel_entry(int8_t* output, int8_t* input, int width, int height) {
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    bool edge_pixel = check_edge(input, width, height, x, y);
    int8_t pixel_value = get_pixel(input, width, height, x, y);

    // Simple deblocking decision logic
    output[y * width + x + 1] = edge_pixel ? pixel_value : 0; // Out-of-bounds write
}
