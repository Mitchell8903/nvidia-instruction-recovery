// task: Fused aHash (grayscale, resize to 16x16, mean, binarize, pack) for uint8_t input, using a fixed-point arithmetic mean
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned char ahash_kernel(char* input, int width, int height, unsigned char* output) {
    const int grid_width = 16;
    const int grid_height = 16;
    __shared__ unsigned short shared_data[grid_width * grid_height];

    // Compute the pixel index in the original image
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        unsigned char pixel = input[idx];
        shared_data[threadIdx.y * grid_width + threadIdx.x] = pixel;
    }

    __syncthreads();

    // Compute the mean of the 16x16 block
    unsigned int sum = 0;
    for (int i = 0; i < grid_height; ++i) {
        for (int j = 0; j < grid_width; ++j) {
            if ((threadIdx.y + i) < grid_height && (threadIdx.x + j) < grid_width) {
                sum += shared_data[i * grid_width + j];
            }
        }
    }

    unsigned int mean = sum / (grid_width * grid_height);

    // Binarize the mean
    unsigned char binarized_mean = (mean > 127) ? 255 : 0;

    // Pack the binarized mean into a single byte
    return binarized_mean;
}

extern "C" __global__ void kernel_entry(char* input, int width, int height, unsigned char* output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / 16 && y < height / 16) {
        if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
        output[y * (width / 16) + x] = ahash_kernel(input, width, height, output);
    }
}
