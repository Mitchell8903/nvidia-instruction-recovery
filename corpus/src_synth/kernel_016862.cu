// task: Evolve 2D Cyclic CA (N=3) next state for int8 cells with von Neumann neighborhood and reflective boundaries, writing to shared memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x: width of the grid, gridDim.y: height of the grid, sharedMemSize: size of shared memory in bytes
// bounds: gridDim.x > 0, gridDim.y > 0, sharedMemSize >= gridDim.x * gridDim.y * sizeof(int8_t)
// launch: (gridDim.x, gridDim.y) with reflect boundary conditions

__device__ int8_t vonNeumannTransition(int8_t cell, int8_t neighbors[4]) {
    // Example transition rule: cell + sum(neighbors)
    return cell + neighbors[0] + neighbors[1] + neighbors[2] + neighbors[3];
}

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ input, int8_t* __restrict__ output, int gridWidth, int gridHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < gridWidth && y < gridHeight) {
        __shared__ int8_t sharedMem[512]; // Assuming max block size of 32 threads
        int8_t neighbors[4];

        int8_t idx = y * gridWidth + x;
        sharedMem[threadIdx.y * blockDim.x + threadIdx.x] = input[idx];
        __syncthreads();

        if (x > 0 && y > 0) {
            neighbors[0] = sharedMem[(threadIdx.y - 1) * blockDim.x + (threadIdx.x - 1)];
        } else {
            neighbors[0] = input[y * gridWidth + x]; // Reflective boundary
        }

        if (x < gridWidth - 1 && y > 0) {
            neighbors[1] = sharedMem[(threadIdx.y - 1) * blockDim.x + threadIdx.x];
        } else {
            neighbors[1] = input[y * gridWidth + x]; // Reflective boundary
        }

        if (x < gridWidth - 1 && y > 0) {
            neighbors[2] = sharedMem[(threadIdx.y) * blockDim.x + (threadIdx.x + 1)];
        } else {
            neighbors[2] = input[y * gridWidth + x]; // Reflective boundary
        }

        if (x < gridWidth - 1 && y > 0) {
            neighbors[3] = sharedMem[(threadIdx.y + 1) * blockDim.x + (threadIdx.x + 1)];
        } else {
            neighbors[3] = input[y * gridWidth + x]; // Reflective boundary
        }

        __syncthreads();

        int8_t nextState = vonNeumannTransition(sharedMem[threadIdx.y * blockDim.x + threadIdx.x], neighbors);
        output[idx] = nextState;
    }
}
