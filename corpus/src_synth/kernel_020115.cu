// task: Compute diffusion flux in a 3D lattice using finite differences (float, periodic boundaries)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   prev_field: float* - input field from previous time step
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: (gridDim.x * blockDim.x) >= width, (gridDim.y * blockDim.y) >= height, (gridDim.z * blockDim.z) >= depth

__device__ float laplacian(const float* prev_field, int x, int y, int z, int width, int height, int depth) {
    float lap = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (!(dx == 0 && dy == 0 && dz == 0)) {
                    int nx = (x + dx + width) % width;
                    int ny = (y + dy + height) % height;
                    int nz = (z + dz + depth) % depth;
                    lap += prev_field[nz * width * height + ny * width + nx];
                }
            }
        }
    }
    return lap * (1.0f / 26.0f);
}

extern "C" __global__ void kernel_entry(float* field, const float* prev_field, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        field[z * width * height + y * width + x] = prev_field[z * width * height + y * width + x] + laplacian(prev_field, x, y, z, width, height, depth);
    }
}
