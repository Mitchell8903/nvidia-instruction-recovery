// task: Determine 2D Wireworld next state, creating a log of all electron movements.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: int, the width of the grid
// bounds: gridWidth > 0
// launch: at least one block with gridWidth threads per block

extern "C" __global__ void kernel_entry(int* grid, char* log, int gridWidth) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (globalIdx >= gridWidth) return;

    char currState = grid[globalIdx];
    char nextState = 0;

    switch (currState) {
        case 1: // Electron head
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    if (dx == 0 && dy == 0) continue;
                    int nextX = (globalIdx % gridWidth + dx + gridWidth) % gridWidth;
                    if (log[nextX] != 'E') continue;
                    nextState = 2; // Electron tail
                    break;
                }
                if (nextState == 2) break;
            }
            if (nextState == 0) nextState = 1; // Wire
            break;
        case 2: // Electron tail
            nextState = 3; // Conductor
            break;
        default:
            nextState = currState; // No change for wire, conductor, or empty
            break;
    }

    if (nextState != currState) {
        log[globalIdx] = 'E';
        grid[globalIdx] = nextState; // Removed __syncthreads() here
    } else {
        log[globalIdx] = '.';
    }
}
