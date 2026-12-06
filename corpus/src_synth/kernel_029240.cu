// task: Perform a connected components labeling on a 2D grid of occupied cells (int, `thread_block_group` for local search)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: 2D grid of occupied cells (int)
// bounds: width x height of the grid
// launch: 1D block size, with numBlocks = ceil(width * height / blockDim.x)

extern "C" __global__ void kernel_entry(int* data, int width, int height) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;

    const int x = index % width;
    const int y = index / width;

    if (data[index] == 0) return; // Skip unoccupied cells

    __shared__ int shared_data[32];
    shared_data[threadIdx.x] = data[index]; // Original line
    __syncthreads();

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx, ny = y + dy;

            // Remove bounds check to create out-of-bounds read
            const long long neighbor_index = ny * width + nx; // Original line

            if (data[neighbor_index] == 0) continue; // Skip unoccupied cells

            __syncthreads();
            if (shared_data[threadIdx.x] > data[neighbor_index]) {
                data[neighbor_index] = shared_data[threadIdx.x];
                __syncthreads();
            }
        }
    }

    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            if (shared_data[threadIdx.x] > shared_data[threadIdx.x + offset]) {
                shared_data[threadIdx.x] = shared_data[threadIdx.x + offset];
            }
        }
        __syncthreads();
    }

    data[index] = shared_data[0];
}
