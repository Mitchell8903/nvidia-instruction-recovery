// task: Simulate 3D Conway's Game of Life next state for `int8` cells, processing slices in parallel using shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_dim[3]: dimensions of the 3D grid (x, y, z)
// bounds: all coordinates are non-negative and less than their respective dimension
// launch: gridDim.x * blockDim.x >= grid_dim[0]
//        gridDim.y * blockDim.y >= grid_dim[1]
//        gridDim.z * blockDim.z >= grid_dim[2]
extern "C" __global__ void kernel_entry(int8_t* __restrict__ in, int8_t* __restrict__ out, const int32_t* grid_dim) {
    const int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const int32_t z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_dim[0] || y >= grid_dim[1] || z >= grid_dim[2]) {
        return;
    }

    __shared__ int8_t shared[16][16][16];
    const int32_t sh_x = threadIdx.x + 8;
    const int32_t sh_y = threadIdx.y + 8;
    const int32_t sh_z = threadIdx.z + 8;

    if (x >= grid_dim[0] - 8 || y >= grid_dim[1] - 8 || z >= grid_dim[2] - 8) {
        shared[sh_x][sh_y][sh_z] = 0;
    } else {
        shared[sh_x][sh_y][sh_z] = in[z * grid_dim[1] * grid_dim[0] + y * grid_dim[0] + x];
    }

    __syncthreads();

    int32_t live_neighbors = 0;
    for (int32_t i = -1; i <= 1; ++i) {
        for (int32_t j = -1; j <= 1; ++j) {
            for (int32_t k = -1; k <= 1; ++k) {
                if (i == 0 && j == 0 && k == 0) continue;
                int32_t nx = x + i, ny = y + j, nz = z + k;
                if (nx >= 0 && nx < grid_dim[0] - 8 && ny >= 0 && ny < grid_dim[1] - 8 && nz >= 0 && nz < grid_dim[2] - 8) {
                    live_neighbors += shared[nx + 8][ny + 8][nz + 8];
                }
            }
        }
    }

    int32_t current_state = shared[sh_x][sh_y][sh_z];
    if (current_state == 1 && (live_neighbors < 2 || live_neighbors > 3)) {
        out[z * grid_dim[1] * grid_dim[0] + y * grid_dim[0] + x + 1] = 0; // Out-of-bounds write
    } else if (current_state == 0 && live_neighbors == 3) {
        out[z * grid_dim[1] * grid_dim[0] + y * grid_dim[0] + x] = 1;
    } else {
        out[z * grid_dim[1] * grid_dim[0] + y * grid_dim[0] + x] = current_state;
    }
}
