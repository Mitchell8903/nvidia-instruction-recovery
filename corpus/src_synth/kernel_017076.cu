// task: Calculate 2D Margolus CA next state (Self-Replicating rules) for `int8` cells with periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int8_t get_cell(int8_t* input, int rows, int cols, int x, int y) {
    return input[(x + cols) % cols + (y + rows) % rows * cols];
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int rows, int cols) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Compute the neighborhood
    int8_t a = get_cell(input, rows, cols, x - 1, y - 1);
    int8_t b = get_cell(input, rows, cols, x, y - 1);
    int8_t c = get_cell(input, rows, cols, x + 1, y - 1);
    int8_t d = get_cell(input, rows, cols, x - 1, y);
    int8_t e = input[x * cols + y]; // Remove __syncthreads() here
    int8_t f = get_cell(input, rows, cols, x + 1, y);
    int8_t g = get_cell(input, rows, cols, x - 1, y + 1);
    int8_t h = get_cell(input, rows, cols, x, y + 1);
    int8_t i = get_cell(input, rows, cols, x + 1, y + 1);

    // Apply Margolus CA rules
    output[x * cols + y] = (a ^ b ^ c ^ d) & (b ^ c ^ e ^ f) & (d ^ f ^ g ^ h) & (f ^ h ^ i ^ a);
}
