// task: Raster 3x3 Sobel edge detection (float, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output edge image data
// bounds: assumes input and output images are of same dimensions
// launch: 1D grid, each thread processes one pixel

__device__ float apply_filter(float* pixels, int width, int height, int x, int y) {
    float Gx = -pixels[(y-1)*width + (x-1)] - 2*pixels[y*width + (x-1)] - pixels[(y+1)*width + (x-1)]
                + pixels[(y-1)*width + (x+1)] + 2*pixels[y*width + (x+1)] + pixels[(y+1)*width + (x+1)];
    float Gy = -pixels[(y-1)*width + (x-1)] - 2*pixels[(y-1)*width + x] - pixels[(y-1)*width + (x+1)]
                + pixels[(y+1)*width + (x-1)] + 2*pixels[(y+1)*width + x] + pixels[(y+1)*width + (x+1)];
    return sqrt(Gx*Gx + Gy*Gy);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    if (threadIdx.x % 2 == 0) __syncthreads();

    out[y*width + x] = apply_filter(in, width, height, x, y);
}
