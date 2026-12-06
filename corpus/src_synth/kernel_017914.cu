// task: Perform multi-source BFS on a 2D grid to find reachable regions (int, shared memory queue).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth: width of the 2D grid, gridHeight: height of the 2D grid, startx: x-coordinate of the starting point, starty: y-coordinate of the starting point, sourceValues: pointer to the source values array, visited: pointer to the visited array
// bounds: 0 <= startx < gridWidth, 0 <= starty < gridHeight, 0 <= sourceValues[i*gridWidth+j] <= 255 for all i, j
// launch: 1 block per row of the grid with blockDim.x = gridDim.x = gridWidth

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, int startx, int starty, char* sourceValues, bool* visited) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridWidth)) return;

    if (visited[idx]) return;

    // Missing __syncthreads() here
    visited[idx] = true;

    int x = static_cast<int>(idx % gridWidth);
    int y = static_cast<int>(idx / gridWidth);

    // Check and enqueue neighbors
    if (x > 0 && !visited[(y * gridWidth) + (x - 1)]) {
        visited[(y * gridWidth) + (x - 1)] = true;
    }
    if (x < (gridWidth - 1) && !visited[(y * gridWidth) + (x + 1)]) {
        visited[(y * gridWidth) + (x + 1)] = true;
    }
    if (y > 0 && !visited[((y - 1) * gridWidth) + x]) {
        visited[((y - 1) * gridWidth) + x] = true;
    }
    if (y < (gridHeight - 1) && !visited[((y + 1) * gridWidth) + x]) {
        visited[((y + 1) * gridWidth) + x] = true;
    }
}
