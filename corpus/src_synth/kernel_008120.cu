// task: Fused Sobel X and Y computation storing to 2-channel output for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image : Input image data as a 2D array of floats
// bounds: input_image dimensions are width x height, width and height are multiples of block size
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

__device__ float sobel_x(float* img, int width, int y, int x) {
    float gx = -img[(y-1)*width + (x-1)] - 2*img[y*width + (x-1)] - img[(y+1)*width + (x-1)]
                + img[(y-1)*width + (x+1)] + 2*img[y*width + (x+1)] + img[(y+1)*width + (x+1)];
    return gx;
}

__device__ float sobel_y(float* img, int width, int y, int x) {
    float gy = -img[(y-1)*width + (x-1)] - 2*img[(y-1)*width + x] - img[(y-1)*width + (x+1)]
                + img[(y+1)*width + (x-1)] + 2*img[(y+1)*width + x] + img[(y+1)*width + (x+1)];
    return gy;
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (y < height && x < width) {
        float gx = sobel_x(input_image, width, y, x);
        float gy = sobel_y(input_image, width, y, x);

        output_image[y*width + x] = sqrt(gx*gx + gy*gy);
    }
}
