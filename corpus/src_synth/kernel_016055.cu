// task: Apply reflective boundary conditions to 2D wave equation (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input/output 2D array of floats
// bounds: width and height are positive integers, width*height is divisible by block size
// launch: gridDim.x * blockDim.x == width and gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float left  = (x > 0) ? data[(y * width) + (x - 1)] : data[(y * width) + x]; // OOB read here
    float right = (x < width - 1) ? data[(y * width) + (x + 1)] : data[(y * width) + x];
    float top   = (y > 0) ? data[((y - 1) * width) + x] : data[((y + 1) * width) + x];
    float bottom= (y < height - 1) ? data[((y + 1) * width) + x] : data[((y - 1) * width) + x];

    data[(y * width) + x] = 2.0f * data[(y * width) + x] - data[(y * width) + x] +
                            left + right + top + bottom;
}
