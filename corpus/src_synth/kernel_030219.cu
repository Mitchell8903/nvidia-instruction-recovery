// task: FDTD 2D TEz Ez update (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dt - time step
//         dx - grid spacing in x direction
//         dy - grid spacing in y direction
//         Ex - electric field x component
//         Ey - electric field y component
//         Ez - electric field z component
// bounds: Ez(0) = Ez(Nx-1) = 0 (Dirichlet boundary conditions)
// launch: Nx * Ny threads, grid stride loop

__device__ float divExEy(float Ex_next, float Ey_next) {
    return (Ex_next + Ey_next) / 2.0f;
}

extern "C" __global__ void kernel_entry(float dt, float dx, float dy, float* Ez, float* Ex_next, float* Ey_next) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i == 0 || i == gridDim.x * blockDim.x - 1 || j == 0 || j == gridDim.y * blockDim.y - 1) return; // Dirichlet boundary condition

    float divExEy_val = divExEy(Ex_next[i + 1], Ey_next[j + 1]);

    Ez[i + j * gridDim.x] += dt * (divExEy_val / (dx * dy));
}
