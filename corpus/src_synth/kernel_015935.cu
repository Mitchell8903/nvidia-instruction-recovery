// task: Apply Dirichlet boundary condition to a 2D temperature field (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, int nx, int ny) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= 0 && i < nx && j >= 0 && j < ny) {
        if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
            u[i * ny + j] = 0.0f; // Dirichlet boundary condition
        } else {
            __syncthreads(); // Barrier divergence here
        }
    }
}
