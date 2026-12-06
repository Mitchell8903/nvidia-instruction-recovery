// task: Calculate 2D Voronoi cell area contribution (double, atomic double add).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x, y: coordinates of a point in the grid
// bounds: grid dimensions are positive
// launch: any grid/block size; assumes grid covers entire space
extern "C" __global__ void kernel_entry(double *grid_x, double *grid_y, int width, int height, double *output) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    double px = grid_x[y * width + x];
    double py = grid_y[y * width + x];

    // Removed __syncthreads() to introduce WAR race
    output[y * width + x] = 0.0;
}
