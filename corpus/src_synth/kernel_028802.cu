// task: Raster viewshed analysis (binary output, ray tracing per cell)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   elevationMap: input elevation data (float), heightMap: input height data (float), viewshedOutput: output viewshed data (char)
// bounds: elevationMap and heightMap have dimensions w x h, where w and h are positive integers
// launch: gridDim.x * blockDim.x must be greater than or equal to the width of the elevation map
// launch: gridDim.y * blockDim.y must be greater than or equal to the height of the elevation map

extern "C" __global__ void kernel_entry(float* elevationMap, float* heightMap, char* viewshedOutput, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) return; // Bounds check

    const float elevation = elevationMap[y * w + x];
    const float height = heightMap[y * w + x];

    char isVisible = 1;

    for (int dx = -w; dx <= w; ++dx) {
        if (dx == 0) continue;
        for (int dy = -h; dy <= h; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue; // Bounds check

            const float neighborElevation = elevationMap[ny * w + nx];
            const float distance = sqrtf(dx * dx + dy * dy);

            if (neighborElevation > elevation - height / distance) {
                isVisible = 0;
                break;
            }
        }

        if (!isVisible) break;
    }

    __syncthreads();

    viewshedOutput[y * w + x] = isVisible;
}
