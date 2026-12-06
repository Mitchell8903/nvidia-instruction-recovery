// task: Identify valid neighbors for 26-connectivity on 3D grid (int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gridDimX, blockDimX, gridDimY, blockDimY, gridDimZ, blockDimZ, x, y, z
// bounds: [0, gridDimX), [0, blockDimX), [0, gridDimY), [0, blockDimY), [0, gridDimZ), [0, blockDimZ)
// launch: (gridDimX, blockDimX) * (gridDimY, blockDimY) * (gridDimZ, blockDimZ)

extern "C" __global__ void kernel_entry(int* output, const int* input, int gridDimX, int blockDimX, int gridDimY, int blockDimY, int gridDimZ, int blockDimZ) {
    int x = blockIdx.x * blockDimX + threadIdx.x;
    int y = blockIdx.y * blockDimY + threadIdx.y;
    int z = blockIdx.z * blockDimZ + threadIdx.z;

    if (x >= gridDimX || y >= gridDimY || z >= gridDimZ) return;

    __shared__ int shared[3][3][3];
    int sx = (threadIdx.x == 0) ? -1 : 0;
    int sy = (threadIdx.y == 0) ? -1 : 0;
    int sz = (threadIdx.z == 0) ? -1 : 0;

    shared[sx + 1][sy + 1][sz + 1] = input[z * gridDimY * gridDimX + y * gridDimX + x];

    if (threadIdx.x < blockDimX / 2) {
        __syncthreads();
    }

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= 0 && nx < gridDimX && ny >= 0 && ny < gridDimY && nz >= 0 && nz < gridDimZ) {
                    output[(nz * gridDimY + ny) * gridDimX + nx] = shared[dx + 1][dy + 1][dz + 1];
                }
            }
        }
    }
}
