// task: Compute `float` magnetic field components on a staggered grid.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Bx, By, Bz: pointers to the output magnetic field components
// bounds: The grid is at least 2x2 in size
// launch: Launch with a grid size of at least (1,1) and block size (min(32, gridDim.x), min(32, gridDim.y))
extern "C" __global__ void kernel_entry(float* Bx, float* By, float* Bz, const int width, const int height) {
    // Calculate global thread index
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height - 1) return;

    // Compute magnetic field components at the staggered grid points
    Bx[x] = (Bx[(y + 1) * width + x] - Bx[y * width + x]) / 0.5f; // Race condition here
}
