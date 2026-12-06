// task: Compute distance transform (float32, Euclidean, two-pass, using texture)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of distances, dimX - width of the 2D grid, dimY - height of the 2D grid
// bounds: dimX > 0, dimY > 0
// launch: (dimX+blockDim.x-1)/blockDim.x, (dimY+blockDim.y-1)/blockDim.y
extern "C" __global__ void kernel_entry(float* data, int dimX, int dimY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimX || y >= dimY) return;

    float minDist = __FLT_MAX__;

    // Compute distance to nearest obstacle in the forward pass
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx >= dimX || ny >= dimY || (nx == x && ny == y)) continue;
            minDist = fminf(minDist, data[ny * dimX + nx]);
        }
    }

    // Update distance
    data[y * dimX + x] = sqrtf(minDist * minDist + 1.0f);

    // Remove the syncthreads() to introduce WAR race
    // __syncthreads();

    // Compute distance to nearest obstacle in the backward pass
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx, ny = y + dy;
            if (nx < 0 || ny < 0 || (nx == x && ny == y)) continue;
            minDist = fminf(minDist, data[ny * dimX + nx]);
        }
    }

    // Update distance
    data[y * dimX + x] = sqrtf(minDist * minDist + 1.0f);
}
