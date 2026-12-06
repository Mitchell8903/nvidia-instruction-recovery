// task: Identify vacancies in a lattice grid (int8, 3D neighborhood check)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input lattice grid, dims: dimensions of the lattice grid
// bounds: dims[0] * dims[1] * dims[2] <= 2^31 - 1, each element in data is [0, 255]
// launch: (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y) * (gridDim.z * blockDim.z) >= dims[0] * dims[1] * dims[2]

__device__ bool check_neighborhood(int8_t* data, int32_t x, int32_t y, int32_t z, int32_t dims[3]) {
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx < 0 || nx >= dims[0] || ny < 0 || ny >= dims[1] || nz < 0 || nz >= dims[2]) return false;
                if (data[nz * dims[0] * dims[1] + ny * dims[0] + nx] != 0) return false;
            }
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int8_t* data, int32_t* result, int32_t dims[3]) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    int32_t z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= dims[0] || y < 0 || y >= dims[1] || z < 0 || z >= dims[2]) return;

    bool is_vacant = check_neighborhood(data, x, y, z, dims);
    result[z * dims[0] * dims[1] + y * dims[0] + x] = is_vacant ? 1 : 0;
}
