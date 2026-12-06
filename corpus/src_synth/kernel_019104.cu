// task: Pad image with zeros (float, 1-pixel border)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image, width: input image width, height: input image height, output: output image
// bounds: input and output images must be at least (width+2) x (height+2) in size
// launch: gridDim.x * blockDim.x >= width + 2, gridDim.y * blockDim.y >= height + 2

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width + 2 || y >= height + 2) return;

    // Calculate the original image coordinates
    int x_inner = x - 1;
    int y_inner = y - 1;

    // Access the input and output images with bounds checking
    float value = input[y_inner * (width + 2) + x_inner];

    if (threadIdx.x < width) {
        __syncthreads();
    }

    output[y * (width + 2) + x] = value;
}
