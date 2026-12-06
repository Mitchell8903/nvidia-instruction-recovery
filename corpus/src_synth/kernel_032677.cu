// task: Reaction-diffusion system update (float, finite difference, 2D grid)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_in (input concentration), u_out (output concentration), dx (grid spacing), dt (time step)
// bounds: grid is at least 3x3
// launch: dim3(blockSize, blockSize) with grid size determined by the input grid dimensions
extern "C" __global__ void kernel_entry(float* u_in, float* u_out, float dx, float dt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 3 || y < 3 || x >= gridDim.x * blockDim.x - 2 || y >= gridDim.y * blockDim.y - 2) {
        u_out[y * (gridDim.x * blockDim.x) + x] = u_in[y * (gridDim.x * blockDim.x) + x];
        return;
    }

    float laplacian = (
        u_in[(y - 1) * (gridDim.x * blockDim.x) + x] +
        u_in[(y + 1) * (gridDim.x * blockDim.x) + x] +
        u_in[y * (gridDim.x * blockDim.x) + (x - 1)] +
        u_in[y * (gridDim.x * blockDim.x) + (x + 1)] -
        4 * u_in[y * (gridDim.x * blockDim.x) + x]
    ) / (dx * dx);

    // Injection point: out of bounds write
    u_out[(y * (gridDim.x * blockDim.x) + x) + 1] = u_in[y * (gridDim.x * blockDim.x) + x] + dt * laplacian;
}
