// task: Simulate 3D Conway's Game of Life next state for `int8` cells, optimized for specific memory access patterns (e.g., z-order curve).
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x = x dimension of the grid, gridDim.y = y dimension of the grid, gridDim.z = z dimension of the grid,
//         blockDim.x = x block size, blockDim.y = y block size, blockDim.z = z block size,
//         sharedMemSize = size of the shared memory to be used per block (in bytes),
//         input = pointer to the input grid in global memory, output = pointer to the output grid in global memory
// bounds: 1 <= x, y, z <= 256
// launch: gridDim.x * blockDim.x must be a multiple of 8,
//        gridDim.y * blockDim.y must be a multiple of 4,
//        gridDim.z * blockDim.z must be a multiple of 2

extern "C" __global__ void kernel_entry(int gridDimX, int gridDimY, int gridDimZ, int blockDimX, int blockDimY, int blockDimZ, size_t sharedMemSize, const char* input, char* output) {
    __shared__ char shared[32 * 8];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= gridDimX || y >= gridDimY || z >= gridDimZ) return;

    long long idx = ((long long)z * gridDimY * gridDimX) + ((long long)y * gridDimX) + x;
    char cell = input[idx];

    int liveNeighbors = 0;
    for (int iz = -1; iz <= 1; ++iz) {
        for (int iy = -1; iy <= 1; ++iy) {
            for (int ix = -1; ix <= 1; ++ix) {
                if (ix == 0 && iy == 0 && iz == 0) continue;
                int nx = x + ix;
                int ny = y + iy;
                int nz = z + iz;
                if (nx < 0 || nx >= gridDimX || ny < 0 || ny >= gridDimY || nz < 0 || nz >= gridDimZ) {
                    liveNeighbors += cell >> ((ix * 3 + iy) * 2);
                } else {
                    int nidx = ((long long)nz * gridDimY * gridDimX) + ((long long)ny * gridDimX) + nx;
                    char ncell = input[nidx];
                    liveNeighbors += (ncell >> ((ix * 3 + iy) * 2)) & 1;
                }
            }
        }
    }

    if (liveNeighbors == 3 || (liveNeighbors == 2 && cell != 0)) {
        shared[threadIdx.x] = 1;
    } else {
        shared[threadIdx.x] = 0;
    }

    __syncthreads();

    output[idx] = (cell << ((threadIdx.x * 3 + threadIdx.y) * 2)) | shared[threadIdx.x];
}
