// task: Determine 2D Wireworld next state, generating a component-level debug trace.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth: int, gridHeight: int, inGrid: char**, outGrid: char**
// bounds: gridWidth and gridHeight are positive integers
// launch: one block per cell; linearized 2D grid

__device__ char getNextState(char currentState, char north, char east, char south, char west) {
    switch (currentState) {
        case '.':
            return '.';
        case 'H':
            return 'T';
        case 'T':
            switch (north + east + south + west) {
                case 0:
                    return 'H';
                default:
                    return 'H';
            }
        default:
            return currentState;
    }
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, char** inGrid, char** outGrid) {
    long long idx = blockIdx.x + gridDim.x * blockIdx.y + blockDim.x * threadIdx.y + threadIdx.x;
    if (idx >= gridWidth * gridHeight) return;

    int x = idx % gridWidth;
    int y = idx / gridWidth;

    char north = (y > 0) ? inGrid[y - 1][x] : '.';
    char east = (x < gridWidth - 1) ? inGrid[y][x + 1] : '.';
    char south = (y < gridHeight - 1) ? inGrid[y + 1][x] : '.';
    char west = (x > 0) ? inGrid[y][x - 1] : '.';

    outGrid[y][x] = getNextState(inGrid[y][x], north, east, south, west);
}
