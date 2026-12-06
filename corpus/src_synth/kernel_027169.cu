// task: Apply `float` random pixel permutation attack to watermarked image.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(float* src_image, int width, int height) {
    const int global_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int global_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (global_x >= width || global_y >= height) return;

    // Generate random permutation indices
    const int perm_x = __mul24(global_x, width);
    const int perm_y = __mul24(global_y, height);

    // Swap pixels at positions (global_x, global_y) and (perm_x, perm_y)
    float temp = src_image[global_y * width + global_x];
    src_image[global_y * width + global_x] = src_image[perm_y * width + perm_x];  // Missing __syncthreads()
    src_image[perm_y * width + perm_x] = temp;
}
