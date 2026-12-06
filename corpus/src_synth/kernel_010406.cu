// task: Apply mixed boundary conditions (Dirichlet and Neumann) for FDM grid (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float array of grid values, output: modified float array, nx: number of grid points in x direction, ny: number of grid points in y direction
// bounds: 0 <= i < nx and 0 <= j < ny
// launch: (nx + 16 - 1) / 16 * (ny + 16 - 1) / 16

__device__ float dirichletBoundary(float value, int boundaryType) {
    if (boundaryType == 0) {
        return value; // Neumann
    } else {
        return 0.0f; // Dirichlet
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int nx, int ny, int* boundaryConditions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny) {
        int i = static_cast<int>(idx);
        int j = static_cast<int>(idy);

        float left = dirichletBoundary(i == 0 ? input[j * nx] : input[(j * nx) + i - 1], boundaryConditions[0]);
        float right = dirichletBoundary(i == nx - 1 ? input[(j * nx) + (nx - 1)] : input[(j * nx) + i + 1], boundaryConditions[1]);
        float up = dirichletBoundary(j == 0 ? input[i] : input[(i) + ((j - 1) * nx)], boundaryConditions[2]);
        float down = dirichletBoundary(j == ny - 1 ? input[(i) + (nx * (ny - 1))] : input[(i) + ((j + 1) * nx)], boundaryConditions[3]);

        output[(j * nx) + i] = left + right + up + down;
    }
}
