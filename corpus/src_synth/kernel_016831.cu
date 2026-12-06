// task: Calculate 2D Totalistic Cellular Automata next state (sum of neighbors) for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int sum_neighbors(const int8_t* __restrict__ input, int width, int x, int y) {
    int sum = 0;
    for (int i = -1; i <= 2; ++i) { // Change to i <= 2
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = (x + i + width) % width;
            int ny = (y + j + width) % width;
            sum += input[ny * width + nx];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int8_t* __restrict__ output, const int8_t* __restrict__ input, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width) return;

    output[y * width + x] = sum_neighbors(input, width, x, y);
}
