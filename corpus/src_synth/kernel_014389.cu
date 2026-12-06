// task: 2D inverse Db6 DWT with shared memory tiling for half data
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TILE_WIDTH 16

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    // args:   input: input image, output: output image, width: image width, height: image height
    // bounds: width and height are multiples of TILE_WIDTH
    // launch: (width/TILE_WIDTH + 1) x (height/TILE_WIDTH + 1)

    __shared__ float shared_mem[TILE_WIDTH][TILE_WIDTH * 2];

    int x = blockIdx.x * TILE_WIDTH + threadIdx.x;
    int y = blockIdx.y * TILE_WIDTH + threadIdx.y;

    if (x < width && y < height) {
        // Load data into shared memory
        shared_mem[threadIdx.y][threadIdx.x] = input[y * width + x];
    }

    __syncthreads();

    // Perform inverse DWT
    for (int k = 1; k <= TILE_WIDTH / 2; k++) {
        int j = k - 1;
        float a = shared_mem[threadIdx.y][threadIdx.x] * (j % 2 == 0 ? 1.0f : -1.0f);
        float b = shared_mem[threadIdx.y][threadIdx.x + TILE_WIDTH / 2] * (j % 2 == 0 ? 1.0f : -1.0f);

        // Perform inverse DWT on a and b
        if (threadIdx.x < TILE_WIDTH / 2) {
            shared_mem[threadIdx.y][threadIdx.x] = (a + b) / 2.0f;
        }
        if (threadIdx.x >= TILE_WIDTH / 2) {
            shared_mem[threadIdx.y][threadIdx.x + TILE_WIDTH / 2] = (b - a) / 2.0f;
        }

        __syncthreads();
    }

    // Store output
    if (x < width && y < height) {
        output[y * width + x] = shared_mem[threadIdx.y][threadIdx.x];
    }
}
