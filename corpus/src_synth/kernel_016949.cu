// task: Simulate 3D Conway's Game of Life next state for `int8` cells, applying a toroidal boundary condition with shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid3d: 3D input array of int8_t cells, x_size * y_size * z_size elements
// bounds: 0 <= x < x_size, 0 <= y < y_size, 0 <= z < z_size
// launch: dim3 blocks(x_size / block.x, y_size / block.y, z_size / block.z), dim3 threads(block.x, block.y, block.z)

extern "C" __global__ void kernel_entry(int8_t* grid3d, int x_size, int y_size, int z_size) {
    __shared__ int8_t shared[16][16][16];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x < 0 || x >= x_size || y < 0 || y >= y_size || z < 0 || z >= z_size) {
        return;
    }

    // Load data into shared memory with toroidal boundary condition
    int nx = x + x_size;
    int ny = y + y_size;
    int nz = z + z_size;

    if (nx % x_size == x && ny % y_size == y && nz % z_size == z) {
        shared[threadIdx.x][threadIdx.y][threadIdx.z] = grid3d[z * y_size * x_size + y * x_size + x];
    } else {
        int sx = nx % x_size;
        int sy = ny % y_size;
        int sz = nz % z_size;
        shared[sx][sy][sz] = grid3d[sz * y_size * x_size + sy * x_size + sx];
    }

    __syncthreads();

    // Calculate next state
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                if (i == 0 && j == 0 && k == 0) continue;
                int sx = (threadIdx.x + i + x_size) % x_size;
                int sy = (threadIdx.y + j + y_size) % y_size;
                int sz = (threadIdx.z + k + z_size) % z_size;
                count += shared[sx][sy][sz];
            }
        }
    }

    // Apply rules of Conway's Game of Life
    if (grid3d[z * y_size * x_size + y * x_size + x] == 1) {
        if (count < 2 || count > 3) {
            shared[threadIdx.x][threadIdx.y][threadIdx.z] = 0;
        }
    } else {
        if (count == 3) {
            shared[threadIdx.x][threadIdx.y][threadIdx.z] = 1;
        }
    }

    __syncthreads();

    // Write result back to global memory with toroidal boundary condition
    if (x < x_size && y < y_size && z < z_size) {
        int nx = x + x_size;
        int ny = y + y_size;
        int nz = z + z_size;

        int sx = nx % x_size;
        int sy = ny % y_size;
        int sz = nz % z_size;

        grid3d[sz * y_size * x_size + sy * x_size + sx + 1] = shared[threadIdx.x][threadIdx.y][threadIdx.z]; // Out-of-bounds write
    }
}
