// task: Reduction sum of absolute differences (SAD) for two images
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img1: pointer to first image data, img2: pointer to second image data, width: width of images in pixels, height: height of images in pixels
// bounds: width and height must be positive integers
// launch: grid size should match the number of blocks needed, block size should match the dimensions of each block

extern "C" __global__ void kernel_entry(char* img1, char* img2, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int offset = idy * width + idx;
        const char diff = img1[offset] - img2[offset];
        __shared__ int shared_diff[16];

        shared_diff[threadIdx.x] = abs(diff);
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_diff[threadIdx.x] += shared_diff[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Injected WAW data race
        img1[offset] = threadIdx.x % 2 ? shared_diff[0] : -shared_diff[0]; // Non-atomic write
    }
}
