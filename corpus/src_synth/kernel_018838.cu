// task: Compute the watershed transform using the "rain fall" analogy, one drop per thread (single step)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input heightmap data, output segment map, temporary storage for min values
// bounds: input is a 2D array of floats, dimensions must be divisible by block size
// launch: grid and block sizes must match the input dimensions

extern "C" __global__ void kernel_entry(float* heights, int* segments, float* mins) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    const int index = y * gridDim.x * blockDim.x + x;
    float min_height = heights[index];

    // Find the minimum height in a 3x3 neighborhood
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < gridDim.x * blockDim.x && ny >= 0 && ny < gridDim.y * blockDim.y) {
                min_height = fmin(min_height, heights[ny * gridDim.x * blockDim.x + nx]);
            }
        }
    }

    mins[index] = min_height;

    // __syncthreads(); // Removed synchronization barrier

    // Assign segment based on the minimum height
    if (heights[index] == min_height) {
        segments[index] = atomicAdd(segments, 1);
    } else {
        segments[index] = -1;
    }
}
