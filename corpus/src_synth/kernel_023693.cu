// task: 3D Gauss-Seidel (odd-even coloring) for Poisson equation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size - dimensions of the grid (x, y, z)
// bounds: grid_size must be even in all dimensions
// launch: block size should ideally match or be a divisor of grid_size to ensure full coverage

extern "C" __global__ void kernel_entry(float* u, float* f, int* grid_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    const int gx = grid_size[0];
    const int gy = grid_size[1];
    const int gz = grid_size[2];

    // Odd-even coloring
    if ((x + y + z) % 2 == 0) {
        __syncthreads();
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                for (int k = -1; k <= 1; ++k) {
                    if (i == 0 && j == 0 && k == 0) continue;
                    int nx = x + i, ny = y + j, nz = z + k;
                    long long idx = nx + nx * gy + nx * gy * gz;
                    if (nx >= 0 && nx < gx && ny >= 0 && ny < gy && nz >= 0 && nz < gz) {
                        u[idx] = f[idx]; // Removed atomicAdd
                    }
                }
            }
        }
    }

    __syncthreads();
}
