// task: Calculate 2D Margolus CA next state (Parity rules) for `int8` cells with periodic boundaries.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int calculate_parity(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (a + b + c + d) % 2;
}

extern "C" __global__ void kernel_entry(
    int8_t *input,
    int8_t *output,
    int width,
    int height
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;

    int8_t a = input[(y - 1 + height) % height * width + (x - 1 + width) % width];
    int8_t b = input[(y - 1 + height) % height * width + x];
    int8_t c = input[y * width + (x - 1 + width) % width];
    int8_t d = input[y * width + x];

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    output[index] = calculate_parity(a, b, c, d);
}
