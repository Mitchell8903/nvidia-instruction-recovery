// task: Simulate `float` land surface runoff using a topographic index model.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   elevation: float* - input elevation data
//         slope:     float* - output slope data
// bounds: grid size is width x height, elevation and slope are 2D arrays with boundary padding
// launch: launch config must have at least one block per row of the grid

extern "C" __global__ void kernel_entry(const float* elevation, float* slope, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Calculate the slopes in x and y directions
    float dx = elevation[idx] - elevation[idx - 1];
    float dy = elevation[idx] - elevation[idx - width];

    // WAW data race vulnerability: non-atomic write to slope[idx]
    slope[idx] = sqrtf(dx * dx + dy * dy);
}
