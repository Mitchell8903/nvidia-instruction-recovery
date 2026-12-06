// task: Determine 2D Wireworld next state, handling border cells with fixed 'empty' state.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid
//         gridHeight - height of the grid
//         gridIn - input grid data (2D char array)
//         gridOut - output grid data (2D char array)
// bounds: gridWidth and gridHeight are positive integers
// launch: gridDim.x * blockDim.x = gridWidth, gridDim.y * blockDim.y = gridHeight

__device__ char getNextState(char cell, char neighbors) {
    switch (cell) {
        case 'H':
            return neighbors == 1 || neighbors == 2 ? 'T' : '.';
        case 'T':
            return 'H';
        default:
            return cell;
    }
}

extern "C" __global__ void kernel_entry(char *gridIn, char *gridOut, int gridWidth, int gridHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) return; // Bounds check

    int idx = y * gridWidth + x;
    char cell = gridIn[idx];
    __shared__ char neighbors[3][3];

    // Load neighbors into shared memory
    if (x > 0 && x < gridWidth - 1 && y > 0 && y < gridHeight - 1) {
        neighbors[1][1] = gridIn[idx]; // Vulnerable: out-of-bounds read here
        neighbors[0][1] = gridIn[idx - gridWidth];
        neighbors[2][1] = gridIn[idx + gridWidth];
        neighbors[1][0] = gridIn[idx - 1];
        neighbors[1][2] = gridIn[idx + 1];
    } else {
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + j;
                int ny = y + i;
                if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                    neighbors[i + 1][j + 1] = gridIn[ny * gridWidth + nx];
                } else {
                    neighbors[i + 1][j + 1] = '.';
                }
            }
        }
    }

    __syncthreads();

    // Calculate the number of 'H' cells in the neighborhood
    int hCount = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (neighbors[i][j] == 'H') ++hCount;
        }
    }

    // Determine the next state
    gridOut[idx] = getNextState(cell, hCount);
}
