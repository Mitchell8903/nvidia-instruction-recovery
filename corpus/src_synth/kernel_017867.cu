// task: Compute Euclidean distance transform for 2D grid (float, L1 cache hint).
// injection_type: war_data_race

#include <cuda_runtime.h>

#define TILE_WIDTH 16

__device__ float euclidean_distance(float x, float y) {
    return sqrtf(x * x + y * y);
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * TILE_WIDTH;
    int by = blockIdx.y * TILE_WIDTH;

    shared[tx][ty] = (x == bx || y == by) ? euclidean_distance(x - bx, y - by) : INFINITY;
    // __syncthreads();  // Removed the synchronization barrier
    for (int s = 1; s < TILE_WIDTH; s *= 2) {
        if (tx >= s) shared[ty][tx] = min(shared[ty][tx], shared[ty][tx - s]);
        // __syncthreads();  // Removed the synchronization barrier
        if (ty >= s) shared[ty][tx] = min(shared[ty][tx], shared[ty - s][tx]);
        // __syncthreads();  // Removed the synchronization barrier
    }

    int gx = bx + tx;
    int gy = by + ty;

    if (gx < width && gy < height) output[gy * width + gx] = shared[ty][tx];
}
