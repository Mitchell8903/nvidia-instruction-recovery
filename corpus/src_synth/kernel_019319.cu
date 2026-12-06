// task: Image downsampling (float, 2x2 average, new image)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_img: input image data, dest_img: output image data, width: original image width, height: original image height
// bounds: width and height must be multiples of 2
// launch: gridDim.x = (width + 1) / 2, gridDim.y = (height + 1) / 2, blockDim.x = 16, blockDim.y = 16

__device__ float get_pixel_value(const float* img, int width, int x, int y) {
    if (x < 0 || x >= width || y < 0 || y >= width) return 0.0f;
    return img[y * width + x];
}

extern "C" __global__ void kernel_entry(const float* src_img, float* dest_img, int width, int height) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int px = (bx * 2 + tx);
    int py = (by * 2 + ty);

    __shared__ float shared[16][16];

    // Load data into shared memory
    if (px < width && py < height) {
        shared[ty][tx] = src_img[py * width + px];
    } else {
        shared[ty][tx] = 0.0f;
    }

    __syncthreads();

    // Average the 2x2 block
    float sum = shared[ty][tx] +
               shared[(ty + 1) % 16][(tx + 0) % 16] +
               shared[(ty + 0) % 16][(tx + 1) % 16] +
               shared[(ty + 1) % 16][(tx + 2) % 16]; // Out-of-bounds read here

    // Write the result to destination image
    if (bx < width / 2 && by < height / 2) {
        dest_img[by * (width / 2) + bx] = sum / 4.0f;
    }
}
