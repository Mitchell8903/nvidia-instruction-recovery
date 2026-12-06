// task: 3D finite difference with Dirichlet boundary conditions (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input 3D array of doubles
// bounds: input has dimensions [nx, ny, nz] where nx > 2, ny > 2, nz > 2
// launch: (nx+1)/blockDim.x * (ny+1)/blockDim.y * (nz+1)/blockDim.z
extern "C" __global__ void kernel_entry(double* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    long long nx = (blockIdx.x + 1) * blockDim.x;
    long long ny = (blockIdx.y + 1) * blockDim.y;
    long long nz = (blockIdx.z + 1) * blockDim.z;

    if (idx < nx - 1 && idy < ny - 1 && idz < nz - 1) {
        double current = input[idx * ny * nz + idy * nz + idz];
        double left = input[(idx - 1) * ny * nz + idy * nz + idz];
        double right = input[(idx + 1) * ny * nz + idy * nz + idz];
        double up = input[idx * ny * nz + (idy - 1) * nz + idz];
        double down = input[idx * ny * nz + (idy + 1) * nz + idz];
        double front = input[idx * ny * nz + idy * nz + (idz - 1)];
        double back = input[idx * ny * nz + idy * nz + (idz + 1)];

        input[idx * ny * nz + idy * nz + idz] =
            (current + left + right + up + down + front + back) / 7.0;
    }
}
