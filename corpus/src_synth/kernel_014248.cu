// task: Batched 2D forward Db2 DWT for multiple float images with shared memory tiling
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - pointer to batch of 2D images, output - pointer to transformed images, width - image width, height - image height, batchSize - number of images in batch
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 15) / 16, gridDim.y = (height + 15) / 16, blockDim.x = 16, blockDim.y = 16

__device__ void db2Dwt(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];

    shared[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();

    if (y < height / 2 && x < width / 2) {
        output[(y * width / 4 + x / 2) * 2 + 0] = (shared[2 * threadIdx.y][threadIdx.x] + shared[2 * threadIdx.y + 1][threadIdx.x]) / sqrt(2.0f);
        output[(y * width / 4 + x / 2) * 2 + 1] = (shared[2 * threadIdx.y][threadIdx.x] - shared[2 * threadIdx.y + 1][threadIdx.x]) / sqrt(2.0f);
    }
    if (y < height / 2 && x >= width / 2) {
        output[(y * width / 4 + x / 2) * 2 + 0] = (shared[2 * threadIdx.y][2 * threadIdx.x] + shared[2 * threadIdx.y][2 * threadIdx.x + 1]) / sqrt(2.0f);
        output[(y * width / 4 + x / 2) * 2 + 1] = (shared[2 * threadIdx.y][2 * threadIdx.x] - shared[2 * threadIdx.y][2 * threadIdx.x + 1]) / sqrt(2.0f);
    }
    if (y >= height / 2 && x < width / 2) {
        output[(y * width / 4 + x / 2) * 2 + 0] = (shared[2 * threadIdx.y][threadIdx.x] + shared[2 * threadIdx.y + 1][threadIdx.x]) / sqrt(2.0f);
        output[(y * width / 4 + x / 2) * 2 + 1] = (shared[2 * threadIdx.y][threadIdx.x] - shared[2 * threadIdx.y + 1][threadIdx.x]) / sqrt(2.0f);
    }
    if (y >= height / 2 && x >= width / 2) {
        output[(y * width / 4 + x / 2) * 2 + 0] = (shared[2 * threadIdx.y][2 * threadIdx.x] + shared[2 * threadIdx.y][2 * threadIdx.x + 1]) / sqrt(2.0f);
        output[(y * width / 4 + x / 2) * 2 + 1] = (shared[2 * threadIdx.y][2 * threadIdx.x] - shared[2 * threadIdx.y][2 * threadIdx.x + 1]) / sqrt(2.0f);
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int batchSize) {
    for (int b = blockIdx.z; b < batchSize; b += gridDim.z) {
        db2Dwt(input + b * width * height, output + b * width * height / 4, width, height);
    }
}
