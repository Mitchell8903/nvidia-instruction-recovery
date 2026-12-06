// task: Compute Sobel X gradient for float image using warp-level shared memory tiling
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_in: input 2D float image, img_out: output 2D float image
// bounds: width > 0, height > 0, width and height are multiples of blockDim.x
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, 
//         blockDim.x = warp size (e.g., 32), gridDim.y = (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    // Warp-level shared memory
    __shared__ float s_img[32][32];

    // Global to shared memory access with bounds check
    if (by * blockDim.y + ty < height && bx * blockDim.x + tx < width) {
        s_img[ty][tx] = img_in[(by * blockDim.y + ty) * width + (bx * blockDim.x + tx)];
    } else {
        s_img[ty][tx] = 0.0f;
    }
    // Removed __syncthreads() to introduce RAW race

    // Warp-level Sobel X gradient computation
    if (ty > 0 && ty < blockDim.y - 1 && tx > 0 && tx < blockDim.x - 1) {
        float gx = 
            (-1.0f * s_img[ty - 1][tx - 1] + 0.0f * s_img[ty][tx - 1] + 1.0f * s_img[ty + 1][tx - 1]) +
            (-2.0f * s_img[ty - 1][tx]   + 0.0f * s_img[ty][tx]   + 2.0f * s_img[ty + 1][tx]) +
            (-1.0f * s_img[ty - 1][tx + 1] + 0.0f * s_img[ty][tx + 1] + 1.0f * s_img[ty + 1][tx + 1]);
        img_out[(by * blockDim.y + ty) * width + (bx * blockDim.x + tx)] = gx;
    }
}
