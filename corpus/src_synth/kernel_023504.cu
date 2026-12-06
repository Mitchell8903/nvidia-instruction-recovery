// task: 3D Red-Black Gauss-Seidel iteration for Poisson equation (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridDim.x: number of blocks in x direction, gridDim.y: number of blocks in y direction,
//         blockDim.x: size of block in x direction, blockDim.y: size of block in y direction,
//         dx2: 1.0 / (gridSizeX * gridSizeX), dy2: 1.0 / (gridSizeY * gridSizeY),
//         dz2: 1.0 / (gridSizeZ * gridSizeZ)
// bounds: input and output arrays are of size (gridSizeX + 2) x (gridSizeY + 2) x (gridSizeZ + 2)
// launch: full grid
extern "C" __global__ void kernel_entry(double* u, double* u_new, int gridSizeX, int gridSizeY, int gridSizeZ, double dx2, double dy2, double dz2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 1 || i >= gridSizeX + 1 || j < 1 || j >= gridSizeY + 1) return; // Boundary check

    for (int k = 1; k <= gridSizeZ; ++k) {
        u_new[i * (gridSizeY + 2) * (gridSizeZ + 2) + j * (gridSizeZ + 2) + k] =
            0.5 * (
                u[(i - 1) * (gridSizeY + 2) * (gridSizeZ + 2) + j * (gridSizeZ + 2) + k] +
                u[(i + 1) * (gridSizeY + 2) * (gridSizeZ + 2) + j * (gridSizeZ + 2) + k] +
                u[i * (gridSizeY + 2) * (gridSizeZ + 2) + (j - 1) * (gridSizeZ + 2) + k] +
                u[i * (gridSizeY + 2) * (gridSizeZ + 2) + (j + 1) * (gridSizeZ + 2) + k] +
                dz2 * u[i * (gridSizeY + 2) * (gridSizeZ + 2) + j * (gridSizeZ + 2) + (k - 1)] +
                dz2 * u[i * (gridSizeY + 2) * (gridSizeZ + 2) + j * (gridSizeZ + 2) + (k + 1)]
            );
        u_new[i * (gridSizeY + 2) * (gridSizeZ + 2) + j * (gridSizeZ + 2) + k + 1] = 0; // Out-of-bounds write
    }
}
