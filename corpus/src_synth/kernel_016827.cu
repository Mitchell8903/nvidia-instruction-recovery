// task: Evolve 3D Cyclic Cellular Automata (N=6) next state for int8 cells with von Neumann neighborhood and periodic boundaries.
// injection_type: oob_write

// args:   gridDim.x - Number of grid blocks in X direction
//         blockDim.x - Number of threads per block in X direction
//         sharedMemSize - Size of shared memory available for each block
// bounds: Grid size is always a power of 2, at least 8x8x8.
// launch: N/A

#include <cuda_runtime.h>

__device__ int8_t evolve_cell(int8_t *cells, long long x, long long y, long long z, int width) {
    __shared__ int8_t cellData[1][3][3];
    cellData[0][1][1] = cells[z * width * width + y * width + x];

    __syncthreads();

    int count = 0;
    for (int i = -1; i <= 2; ++i) { // Shifted write index by +1
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                if (!(i == 0 && j == 0 && k == 0)) {
                    int8_t neighbor = cells[(z + k) * width * width + (y + j) * width + (x + i)];
                    count += neighbor & 1;
                }
            }
        }
    }

    return cellData[0][1][1] ^ (count == 3);
}

extern "C" __global__ void kernel_entry(int8_t *cells, int width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < width && z < width) {
        cells[z * width * width + y * width + x] = evolve_cell(cells, x, y, z, width);
    }
}
