// task: 2D Jacobi iteration for Laplace equation with texture memory input (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u_new, double* u_old, int width, int height, double alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    long long idx = y * static_cast<long long>(width) + x;
    u_new[idx] = alpha * (
        u_old[idx - 1] + // left
        u_old[idx + 1] + // right
        u_old[idx - width] + // top
        u_old[idx + width] // bottom
    ) + (1.0 - 4.0 * alpha) * u_old[idx];
}
