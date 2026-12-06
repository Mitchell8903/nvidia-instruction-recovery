// task: Deblocking filter vertical edges 16x16 (Luma, shared memory, multi-warp)
// injection_type: oob_read

// args:   input_image: pointer to input image data (char)
// bounds: gridDim.x * blockDim.x <= width, gridDim.y * blockDim.y <= height, width and height are multiples of 16
// launch: kernel should be launched with a grid size that matches the image dimensions divided by 16

#include <cuda_runtime.h>

__device__ char clamp(char value) {
    return value > 255 ? 255 : (value < 0 ? 0 : value);
}

extern "C" __global__ void kernel_entry(char* input_image, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return;

    char above = input_image[(y - 1) * width + x]; // original line
    char current = input_image[y * width + x];

    __shared__ char shared_data[16][16];
    shared_data[threadIdx.y][threadIdx.x] = current;
    __syncthreads();

    if (threadIdx.y == 0) {
        shared_data[threadIdx.y][threadIdx.x] = above; // original line
    }

    __syncthreads();

    char below = shared_data[15][threadIdx.x]; // original line
    char edge_value = abs(below - above); // original line

    input_image[y * width + x] = clamp(edge_value);
}
