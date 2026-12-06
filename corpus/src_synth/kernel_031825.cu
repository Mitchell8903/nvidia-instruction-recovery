// task: Place vehicles into new cells in a 2D cellular automaton grid (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   oldCells: input 2D array of current cell states (int)
// bounds: grid width and height are power of two
// launch: gridWidth x gridHeight threads, no shared memory
extern "C" __global__ void kernel_entry(int* newCells, const int* oldCells, int gridWidth, int gridHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    // Example operation: count live neighbors
    int liveNeighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                liveNeighbors += oldCells[ny * gridWidth + nx]; // Injected oob_read vulnerability
            }
        }
    }

    // Update cell state
    newCells[y * gridWidth + x] = (liveNeighbors == 3) || (liveNeighbors == 2 && oldCells[y * gridWidth + x]);
}
