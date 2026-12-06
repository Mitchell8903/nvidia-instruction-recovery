// task: Simulate 2D Margolus Cellular Automata next state for int8 cells using 2x2 block rules and fixed boundaries.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int8_t apply_rule(int8_t a, int8_t b, int8_t c, int8_t d) {
    // Example rule: sum of neighbors modulo 4
    return (a + b + c + d) % 4;
}

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ input,
    int8_t* __restrict__ output,
    int width, int height)
{
    // Bounds check to prevent out-of-bounds reads
    if (blockIdx.x * blockDim.x + threadIdx.x >= width ||
        blockIdx.y * blockDim.y + threadIdx.y >= height) {
        return;
    }

    // Calculate global index
    long long global_index = blockIdx.x * blockDim.x * height +
                             blockIdx.y * blockDim.y * width +
                             threadIdx.x * height +
                             threadIdx.y;

    // Read local memory into shared memory for safe access
    __shared__ int8_t sdata[2][2];
    sdata[threadIdx.x % 2][threadIdx.y % 2] = input[global_index];

    // Calculate indices of neighbors
    long long left = (threadIdx.x == 0) ? width - 1 : threadIdx.x;
    long long right = (threadIdx.x + 1) % width;
    long long above = (threadIdx.y == 0) ? height - 1 : threadIdx.y;
    long long below = (threadIdx.y + 1) % height;

    // Get neighbors from shared memory
    int8_t a = sdata[(left / 2) % 2][(above / 2) % 2];
    int8_t b = sdata[(right / 2) % 2][(above / 2) % 2];
    int8_t c = sdata[(left / 2) % 2][(below / 2) % 2];
    int8_t d = sdata[(right / 2) % 2][(below / 2) % 2];

    // Apply rule and write to output
    output[global_index] = apply_rule(a, b, c, d);
}
