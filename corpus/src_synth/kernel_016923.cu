// task: Determine 2D Totalistic CA next state for `int8` cells with Moore neighborhood and periodic boundaries, using 1D texture for rule lookup.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth: int8_t, gridHeight: int8_t, rules: char*, output: int8_t*
// bounds: gridWidth > 0, gridHeight > 0, rules length 512 (2^8 + 2)
// launch: (gridWidth / blockDim.x + 1) * (gridHeight / blockDim.y + 1), blockDim.x = 32, blockDim.y = 32
extern "C" __global__ void kernel_entry(int8_t* grid, int8_t gridWidth, int8_t gridHeight, char* rules, int8_t* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    int idx = y * gridWidth + x;
    int sum = 0;

    // Sample Moore neighborhood with periodic boundaries
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = (x + gridWidth + i) % gridWidth;
            int ny = (y + gridHeight + j) % gridHeight;
            sum += grid[ny * gridWidth + nx];
        }
    }

    // Lookup rule and update output
    output[idx] = rules[sum + 256];
}

__device__ void __check_bounds(int x, int y, int width, int height) {
    if (x < 0 || x >= width || y < 0 || y >= height) {
        // Handle out-of-bounds access here, e.g., zero the value
        // This is a placeholder; actual handling may vary based on requirements
    }
}
