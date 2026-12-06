// task: Compute 2D `float` finite difference operator for streamfunction vorticity equation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* v, float* omega, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < nx - 1 && y >= 1 && y < ny - 1) {
        omega[y * nx + x] = (u[y * nx + x + 1] - u[y * nx + x - 1]) * 0.5f + (v[(y + 1) * nx + x] - v[(y - 1) * nx + x]) * 0.5f;
    }
}
