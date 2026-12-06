// task: Determine if a cell is near a boundary (int mask)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, mask: output mask array, width: width of the grid, height: height of the grid
// bounds: width and height are positive integers
// launch: grid size (1, 1), block size (width, height)
extern "C" __global__ void kernel_entry(int* in_data, int* mask, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ int shared_data[32];
    int idx = threadIdx.x;
    shared_data[idx] = in_data[y * width + x];
    // Removed __syncthreads()

    int near_boundary = 0;
    if (x == 0 || x == width - 1) near_boundary = 1;
    if (y == 0 || y == height - 1) near_boundary = 1;

    mask[y * width + x] = near_boundary; // Race condition here
}
