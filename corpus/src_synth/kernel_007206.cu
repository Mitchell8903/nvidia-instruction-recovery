// task: Compute 2D central difference derivative (dx, dy) for pressure (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pressure: float pointer to input pressure values
// bounds: pressure is at least 2x2 in dimensions
// launch: grid and block sizes are multiples of 2, pressure has even width
extern "C" __global__ void kernel_entry(float* pressure) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < gridDim.x * blockDim.x - 1 && y > 0 && y < gridDim.y * blockDim.y - 1) {
        float dx = pressure[(y * (gridDim.x * blockDim.x) + x + 1)] - pressure[(y * (gridDim.x * blockDim.x) + x - 1)];
        float dy = pressure[((y + 1) * (gridDim.x * blockDim.x) + x)] - pressure[(y * (gridDim.x * blockDim.x) + x)];

        // Store the results back to memory
        pressure[(y * (gridDim.x * blockDim.x) + x)] = dx;
    }
}
