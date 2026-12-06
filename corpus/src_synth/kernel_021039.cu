// task: Perform flood fill on a 2D grid to find reachable areas (int, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* grid - input/output grid data, int width - grid width, int height - grid height, int startX - starting X coordinate, int startY - starting Y coordinate
// bounds: width > 0, height > 0, startX >= 0, startY >= 0, startX < width, startY < height
// launch: blockDim.x * blockDim.y == width * height

__device__ void floodFill(int* grid, int width, int height, int startX, int startY, int fillValue) {
    __shared__ int sharedGrid[32][32];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x < width && y < height) {
        int index = y * width + x;
        sharedGrid[threadIdx.y][threadIdx.x] = grid[index];
    }
    
    // Remove the first __syncthreads()

    // Process the shared data
    if (x < width - 1 && y < height) {
        int currentIndex = y * width + x;
        int rightIndex = y * width + (x + 1);

        if (sharedGrid[threadIdx.y][threadIdx.x] == 0) {
            if (sharedGrid[threadIdx.y][threadIdx.x + 1] != fillValue) {
                grid[rightIndex] = fillValue; // This read can race with the write above
            }
        }
    }

    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* grid, int width, int height, int startX, int startY, int fillValue) {
    floodFill(grid, width, height, startX, startY, fillValue);
}
