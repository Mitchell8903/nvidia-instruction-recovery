// task: 3D Jacobi iteration for Laplace equation with texture memory input (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *u, double *unew, const int nx, const int ny, const int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
        unew[z * nx * ny + y * nx + x] = (
            u[(z - 1) * nx * ny + y * nx + x] +
            u[(z + 1) * nx * ny + y * nx + x] +
            u[z * nx * ny + (y - 1) * nx + x] +
            u[z * nx * ny + (y + 1) * nx + x] +
            u[z * nx * ny + y * nx + (x - 1)] +
            u[z * nx * ny + y * nx + (x + 1)]
        );
    }
}
