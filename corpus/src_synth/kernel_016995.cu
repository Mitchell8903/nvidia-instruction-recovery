// task: Evolve 2D GoL next state for `int8` cells, where boundary cells are handled by separate threads/blocks.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gridW, gridH, cellPtr
// bounds: gridW and gridH must be >= 1
// launch: each thread/block handles one cell

extern "C" __global__ void kernel_entry(int8_t* cellPtr, int gridW, int gridH) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < gridW && y >= 0 && y < gridH) {
        __shared__ int8_t sharedCell[3][3];
        int8_t* row = &cellPtr[y * gridW];

        // Load neighbors and current cell into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + j;
                int ny = y + i;
                if (nx >= 0 && nx < gridW && ny >= 0 && ny < gridH) {
                    sharedCell[i+1][j+1] = row[nx];
                } else {
                    sharedCell[i+1][j+1] = 0; // Boundary condition
                }
            }
        }

        // Count live neighbors
        int liveNeighbors = 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (!(i == 1 && j == 1)) {
                    liveNeighbors += sharedCell[i][j];
                }
            }
        }

        // Apply GoL rules
        int8_t& cell = row[x];
        int nextState = 0;
        if (cell > 0) { // Current cell is alive
            if (liveNeighbors == 2 || liveNeighbors == 3) {
                nextState = 1;
            }
        } else { // Current cell is dead
            if (liveNeighbors == 3) {
                nextState = 1;
            }
        }

        // Write next state to global memory
        cell = nextState; // Removed __syncthreads() here
    }
}
