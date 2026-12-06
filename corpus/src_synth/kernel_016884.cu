// task: Compute 2D GoL next state (B25/S45 - "Life without Death") for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input grid, output: pointer to output grid, width: grid width in bytes, height: grid height
// bounds: width > 0, height > 0, input and output are 2D arrays of int8_t
// launch: grid stride loop, periodic boundaries

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, size_t width, size_t height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int8_t cell = input[y * width / sizeof(int8_t) + x];
        int count = 0;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dy == 0 && dx == 0) continue;
                int nx = (x + dx + width) % width;
                int ny = (y + dy + height) % height;
                count += input[ny * width / sizeof(int8_t) + nx];
            }
        }

        output[y * width / sizeof(int8_t) + x] = (count == 3 || (cell && count == 4)) ? cell : 0; // Removed __syncthreads()
    }
}
