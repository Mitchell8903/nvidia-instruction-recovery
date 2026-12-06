// task: Raster local relief (float, 3x3 window, min/max difference)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inData: input heightmap data, float* - bounds: [gridDim.x * blockDim.x][gridDim.y * blockDim.y]
// bounds: gridDim and blockDim are powers of 2, launch with min(gridDim.x, blockDim.x) = 16
// launch: 1D block per 3x3 window in the heightmap

extern "C" __global__ void kernel_entry(float* outData, const float* inData) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridDim.x * blockDim.x - 2 && y < gridDim.y * blockDim.y - 2) {
        outData[y * gridDim.x * blockDim.x + x] = inData[(y + 0) * gridDim.x * blockDim.x + x + 1]; // WAW data race
    } else {
        outData[y * gridDim.x * blockDim.x + x] = 0.0f; // boundary conditions
    }
}
