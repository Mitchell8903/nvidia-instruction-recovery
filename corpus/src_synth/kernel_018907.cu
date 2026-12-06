// task: Compute image Y-gradient (float, Prewitt 3x3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data in float format, width: width of the image, height: height of the image, output: output gradient data in float format
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float prewitt_x(float* input, int x, int y, int width) {
    float dx = -input[(y + 0) * width + (x - 1)] - input[(y - 1) * width + (x - 1)] + input[(y + 1) * width + (x + 1)] + input[(y - 1) * width + (x + 1)];
    return dx;
}

__device__ float prewitt_y(float* input, int x, int y, int width) {
    float dy = input[(y + 1) * width + (x + 0)] + input[(y + 1) * width + (x - 1)] + input[(y - 1) * width + (x + 0)] + input[(y - 1) * width + (x - 1)] - input[(y + 1) * width + (x + 2)] - input[(y + 1) * width + (x - 2)] - input[(y - 1) * width + (x + 2)] - input[(y - 1) * width + (x - 2)];
    return dy;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gx = prewitt_x(input, x, y, width);
    __syncthreads();  // Remove this line to introduce the race
    float gy = prewitt_y(input, x, y, width);

    output[y * width + x] = sqrtf(gx * gx + gy * gy);
}
