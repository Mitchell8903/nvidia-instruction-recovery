// task: Calculate 2D Laplacian of geopotential height using a 5-point stencil (double).
// injection_type: safe

#include <cuda_runtime.h>

// args:   gph: input geopotential height grid, lap: output laplacian grid, 
// bounds: gph is a 2D array with dimensions width x height; lap has the same dimensions
// launch: (width + 2) x (height + 2)
extern "C" __global__ void kernel_entry(double* gph, double* lap, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    lap[y * width + x] = 
        gph[(y-1) * width + x] +
        gph[(y+1) * width + x] +
        gph[y * width + (x-1)] +
        gph[y * width + (x+1)] -
        4.0 * gph[y * width + x];
}
