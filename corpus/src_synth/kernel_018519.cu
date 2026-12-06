// task: Compute integral image (summed area table) for float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_image: input float image, out_image: output integral image, width: image width, height: image height
// bounds: width and height are positive integers
// launch: 1D grid with block size of at least (16, 16)
extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sdata[16][17];

    sdata[threadIdx.y][threadIdx.x] = in_image[y * width + x];
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (threadIdx.x >= s) {
            sdata[threadIdx.y][threadIdx.x] += sdata[threadIdx.y][threadIdx.x - s];
        }
        __syncthreads();
    }

    int base_x = blockIdx.x * blockDim.x;
    for (int s = 1; s < blockDim.y; s *= 2) {
        if (threadIdx.y >= s && x < width) { // Moved barrier inside branch
            sdata[threadIdx.y][threadIdx.x] += sdata[threadIdx.y - s][threadIdx.x];
        }
        __syncthreads();
    }

    if (x < width && y < height) {
        out_image[y * width + x] = sdata[threadIdx.y][threadIdx.x];
    }
}
