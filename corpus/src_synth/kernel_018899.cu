// task: Compute fused X, Y gradients (float, Sobel 3x3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: width of the image, height: height of the image, dx_out: output gradient X pointer, dy_out: output gradient Y pointer
// bounds: input has at least (width+2)x(height+2) elements to account for boundary conditions
// launch: gridDim.x = ceil(width/16.0), blockDim.x = 16; gridDim.y = ceil(height/16.0), blockDim.y = 16

__device__ float sobel_x(float* input, int width, int height, int x, int y) {
    return -input[(y-1)*width + (x-1)] - 2*input[y*width + (x-1)] - input[(y+1)*width + (x-1)]
           + input[(y-1)*width + (x+1)] + 2*input[y*width + (x+1)] + input[(y+1)*width + (x+1)];
}

__device__ float sobel_y(float* input, int width, int height, int x, int y) {
    return -input[(y-1)*width + (x-1)] - 2*input[(y-1)*width + x] - input[(y-1)*width + (x+1)]
           + input[(y+1)*width + (x-1)] + 2*input[(y+1)*width + x] + input[(y+1)*width + (x+1)];
}

extern "C" __global__ void kernel_entry(float* input, float* dx_out, float* dy_out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    // Remove __syncthreads() here
    float grad_x = sobel_x(input, width, height, idx, idy);
    float grad_y = sobel_y(input, width, height, idx, idy);

    dx_out[idy*width + idx] = grad_x;
    dy_out[idy*width + idx] = grad_y;
}
