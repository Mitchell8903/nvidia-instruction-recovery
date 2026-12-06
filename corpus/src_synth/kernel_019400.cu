// task: Census transform (uint8, 9x9 window, 80-bit descriptor, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, output: output descriptors, width: image width, height: image height
// bounds: width >= 1, height >= 1, width % 32 == 0, height % 8 == 0
// launch: gridDim.x = (width + 31) / 32, gridDim.y = (height + 7) / 8, blockDim.x = 32, blockDim.y = 8

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned long long* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ unsigned char shared_mem[32][9];

    // Load 9x9 window into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -4; j <= 4; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared_mem[threadIdx.x][i + 1] = input[sy * width + sx];
            } else {
                shared_mem[threadIdx.x][i + 1] = 0; // Boundary padding
            }
        }
    }

    __syncthreads();

    unsigned long long descriptor = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -4; j <= 4; ++j) {
            int idx = ((i + 1) * 32 + threadIdx.x) * 9 + (j + 5);
            descriptor |= static_cast<unsigned long long>(shared_mem[threadIdx.x][i + 1]) << idx;
        }
    }

    output[y * width / 32 + x] = descriptor;
}
