// task: Compute residual for 3D finite volume discretization (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   U: input field, du: output residual, dx: grid spacing in x direction
// bounds: U is valid for indices [0:Nx-1, 0:Ny-1, 0:Nz-1]
// launch: Nx * Ny * Nz threads, 1 block

__device__ float laplacian(float* U, long long i, long long j, long long k, int Nx, int Ny) {
    float lap = 0.0f;
    if (i > 0 && i < Nx - 1)
        lap += U[(i - 1) + j * Nx + k * Nx * Ny];
    if (i < Nx - 1)
        lap -= 2.0f * U[i + j * Nx + k * Nx * Ny];
    if (i > 0)
        lap += U[(i + 1) + j * Nx + k * Nx * Ny];
    return lap;
}

extern "C" __global__ void kernel_entry(float* U, float* du, int Nx, int Ny, int Nz, float dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < Nx && idy < Ny && idz < Nz) {
        float lap = laplacian(U, idx, idy, idz, Nx, Ny);
        du[idx + idy * Nx + idz * Nx * Ny] = lap / dx / dx;
    }
}
