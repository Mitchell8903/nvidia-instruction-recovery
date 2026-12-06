// task: FEM apply Neumann boundary conditions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* u,
    float* du,
    int nx,
    int ny,
    int nz,
    float dt,
    float dx,
    float dy,
    float dz) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        const long long linear_idx = idz * nx * ny + idy * nx + idx;
        
        // Neumann boundary conditions in x-direction
        if (idx == 0) {
            du[linear_idx] += dt / dx * u[linear_idx]; // Out-of-bounds read here
        } else if (idx == nx - 1) {
            du[linear_idx] -= dt / dx * u[linear_idx];
        }

        // Neumann boundary conditions in y-direction
        if (idy == 0) {
            du[linear_idx] += dt / dy * u[linear_idx];
        } else if (idy == ny - 1) {
            du[linear_idx] -= dt / dy * u[linear_idx];
        }

        // Neumann boundary conditions in z-direction
        if (idz == 0) {
            du[linear_idx] += dt / dz * u[linear_idx];
        } else if (idz == nz - 1) {
            du[linear_idx] -= dt / dz * u[linear_idx];
        }
    }
}
