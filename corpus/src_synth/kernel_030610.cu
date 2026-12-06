// task: FDTD 2D pressure field update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_pressure_field: pointer to previous pressure field
//         curr_pressure_field: pointer to current pressure field
//         dx: grid spacing in x direction
//         dy: grid spacing in y direction
//         dt: time step
// bounds: positive grid size, boundary cells are not updated
// launch: 1D block and grid sizes must match the grid size

__device__ float laplacian(float* prev_field, int idx, int width, int height) {
    const int i = idx / width;
    const int j = idx % width;
    if (i == 0 || i == height - 1 || j == 0 || j == width - 1) return 0.0f;
    return prev_field[idx] - 
           (prev_field[(i-1)*width + j] + prev_field[(i+1)*width + j] +
            prev_field[i*width + (j-1)] + prev_field[i*width + (j+1)]) * 0.25f;
}

extern "C" __global__ void kernel_entry(float* prev_pressure, float* curr_pressure, float dx, float dy, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    curr_pressure[idx] = prev_pressure[idx] +
                         laplacian(prev_pressure, idx, gridDim.x, blockDim.x) * (dt * dt / (dx * dx)) +
                         laplacian(prev_pressure, idx, gridDim.y, blockDim.y) * (dt * dt / (dy * dy));
}
