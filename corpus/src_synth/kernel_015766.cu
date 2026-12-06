// task: Apply `double` boundary conditions using ghost cells for a 3D finite volume scheme.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u, double* ghost_u, int nx, int ny, int nz) {
    // args:   u - input/output field
    // bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
    // launch: (nx + 2) x (ny + 2) x (nz + 2)

    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    int z = blockIdx.z * blockDim.z + threadIdx.z - 1;

    // Boundary conditions with ghost cells
    if (x < 0)       { u[z*ny*nx + y*nx + x] = ghost_u[z*ny*nx + y*nx + nx]; }
    else if (x >= nx) { u[z*ny*nx + y*nx + x] = ghost_u[z*ny*nx + y*nx]; }

    if (y < 0)       { u[z*ny*nx + y*nx + x] = ghost_u[z*ny*nx + ny*nx + x]; }
    else if (y >= ny) { u[z*ny*nx + y*nx + x] = ghost_u[z*ny*nx + x]; }

    if (z < 0)       { u[z*ny*nx + y*nx + x] = ghost_u[(nz-1)*ny*nx + y*nx + x]; }
    else if (z >= nz) { u[z*ny*nx + y*nx + x] = ghost_u[z*ny*nx + y*nx + x]; }

    int tid = threadIdx.x;
    if (tid < blockDim.x / 2) {
        __syncthreads();
    }
}
