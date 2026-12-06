// task: 3D 27-point stencil for diffusion (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size - dimensions of the 3D grid (int)
// bounds: grid_size must be >= 1
// launch: [grid_size, grid_size, grid_size] with block size [1, 1, 1]

extern "C" __global__ void kernel_entry(double* input, double* output, int grid_size) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_size || y >= grid_size || z >= grid_size) return;

    double sum = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                long long nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < grid_size && ny >= 0 && ny < grid_size && nz >= 0 && nz < grid_size) {
                    sum += input[nx * grid_size * grid_size + ny * grid_size + nz];
                }
            }
        }
    }

    output[x * grid_size * grid_size + y * grid_size + z] = sum / 27.0;
}
