// task: Raster focal sum for int8 (int8 input, int output, 3x3 window, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* __restrict__ input,
    char* __restrict__ output,
    int width,
    int height) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) {
        return;
    }

    extern __shared__ char shared_mem[];
    char* shared_row = &shared_mem[threadIdx.x * 3];

    int idx = row * width + col;
    int offset = idx - width * 2 - 1;

    // Load the central pixel and its neighbors into shared memory
    if (row > 0 && row < height - 1 && col > 0 && col < width - 1) {
        shared_row[1] = input[offset];
        __syncthreads();

        // WAW race here: multiple threads write to the same address
        shared_row[0] = threadIdx.x; // plain non-atomic write
        shared_row[2] = threadIdx.y;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (row + i >= 0 && row + i < height && col + j >= 0 && col + j < width) {
                    output[idx + i * width + j] = input[offset + i * width + j];
                }
            }
        }
    }

    __syncthreads();

    // Perform the raster focal sum
    if (row > 0 && row < height - 1 && col > 0 && col < width - 1) {
        int sum = 0;
        for (int i = 0; i <= 2; ++i) {
            for (int j = 0; j <= 2; ++j) {
                sum += shared_row[i * 3 + j];
            }
        }
        output[idx] = char(sum / 9);
    }
}
