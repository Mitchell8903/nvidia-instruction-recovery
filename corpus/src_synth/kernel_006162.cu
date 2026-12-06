// task: Initialize a 3D velocity field for fluid simulation (float, analytical expression)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_dimX, grid_dimY, grid_dimZ - dimensions of the velocity field grid
// bounds: grid indices are non-negative integers less than their respective dimension
// launch: 1D block and grid sizes must match grid dimensions

__device__ float analyticalVelocity(float x, float y, float z) {
    // Example analytical expression for velocity
    return sin(x) * cos(y) + z * z;
}

extern "C" __global__ void kernel_entry(float* velocityField, int grid_dimX, int grid_dimY, int grid_dimZ) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_dimX * grid_dimY * grid_dimZ) return;

    int x = idx % grid_dimX;
    int y = (idx / grid_dimX) % grid_dimY;
    int z = idx / (grid_dimX * grid_dimY);

    velocityField[idx] = analyticalVelocity(float(x), float(y), float(z)); // WAW race introduced
}
