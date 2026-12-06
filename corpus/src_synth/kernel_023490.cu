// task: 3D explicit 7-point stencil for Heat equation (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridX: width of the grid, gridY: height of the grid, gridZ: depth of the grid
// bounds: gridX, gridY, gridZ >= 3 (to accommodate stencil)
// launch: gridDim.x * blockDim.x == gridX - 2, gridDim.y * blockDim.y == gridY - 2, gridDim.z * blockDim.z == gridZ - 2

__device__ double stencil(double* __restrict__ u_new, double* __restrict__ u_old, int idx, int idy, int idz, int width, int height) {
    double sum = 0.0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int x = idx + i, y = idy + j, z = idz + k;
                if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < width) {
                    sum += u_old[(z * height + y) * width + x];
                }
            }
        }
    }
    return sum / 27.0;
}

extern "C" __global__ void kernel_entry(double* __restrict__ u_new, double* __restrict__ u_old, int gridX, int gridY, int gridZ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int idy = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int idz = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (idx < gridX - 1 && idy < gridY - 1 && idz < gridZ - 1) {
        u_new[(idz * gridY + idy) * gridX + idx] = stencil(u_new, u_old, idx, idy, idz, gridX, gridY);
    }
}
