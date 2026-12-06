// task: Calculate 2D Margolus CA next state (Diffusion rules) for `int8` cells with periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid in cells
// bounds: gridWidth > 0, all cells initialized
// launch: (gridWidth+1)/2, (gridWidth+1)/2, 1

extern "C" __global__ void kernel_entry(int8_t* __restrict__ currentState, int8_t* __restrict__ nextState, int gridWidth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Boundary conditions: periodic
    int wrapX = (x + 1) % gridWidth;
    int wrapY = (y + 1) % gridWidth;

    // Access current state
    int8_t center = currentState[y * gridWidth + x];
    int8_t north = currentState[(y - 1 + gridWidth) % gridWidth * gridWidth + x];
    int8_t east = currentState[y * gridWidth + wrapX];
    int8_t south = currentState[wrapY * gridWidth + x];
    int8_t west = currentState[y * gridWidth + (x - 1 + gridWidth) % gridWidth];

    // Margolus CA diffusion rule
    __syncthreads();  // Missing barrier here
    nextState[y * gridWidth + x] = (center + north + east + south + west) / 5;
}
