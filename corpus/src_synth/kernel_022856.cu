// task: Initialize particle positions (double) for a grid-based particle distribution.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: int - width of the grid
//         gridHeight: int - height of the grid
//         particlesPerCell: int - number of particles to place in each cell
// bounds: gridWidth > 0, gridHeight > 0, particlesPerCell > 0
// launch: (gridWidth * gridHeight) threads per block, single block
extern "C" __global__ void kernel_entry(int* positions, int gridWidth, int gridHeight, int particlesPerCell) {
    const long long cellIndex = blockIdx.x + blockIdx.y * gridDim.x;
    if (cellIndex >= gridWidth * gridHeight) return;

    const int cellWidth = gridWidth / blockDim.x;
    const int cellHeight = gridHeight / blockDim.y;
    const int particleIndex = threadIdx.x % particlesPerCell;

    const int x = cellIndex % cellWidth * cellWidth + threadIdx.x / particlesPerCell;
    const int y = cellIndex / cellWidth * cellHeight + threadIdx.x / particlesPerCell;

    if (x < gridWidth && y < gridHeight) {
        positions[cellIndex * particlesPerCell + particleIndex] = x + y * gridWidth; // Removed __syncthreads()
    }
}
