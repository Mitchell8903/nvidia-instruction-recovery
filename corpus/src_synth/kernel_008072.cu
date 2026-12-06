// task: Compute Sobel gradient magnitude for half image
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sobel_filter(float* input_image, int width, int height, int x, int y) {
    float gx = -input_image[(y-1)*width + (x-1)] - 2*input_image[y*width + (x-1)] - input_image[(y+1)*width + (x-1)]
               + input_image[(y-1)*width + (x+1)] + 2*input_image[y*width + (x+1)] + input_image[(y+1)*width + (x+1)];
    float gy = -input_image[(y-1)*width + (x-1)] - 2*input_image[(y-1)*width + x] - input_image[(y-1)*width + (x+1)]
               + input_image[(y+1)*width + (x-1)] + 2*input_image[(y+1)*width + x] + input_image[(y+1)*width + (x+1)];
    return sqrtf(gx*gx + gy*gy);
}

extern "C" __global__ void kernel_entry(char* input_image, float* output_sobel, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        output_sobel[(y+1)*width + x] = sobel_filter((float*)input_image, width, height, x, y); // out of bounds write
    }
}
