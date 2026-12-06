// task: Determine optimal vehicle routing based on A* algorithm (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gridDim.x, blockDim.x - grid size and block size for the A* algorithm
// bounds: gridDim.x and blockDim.x are positive integers
// launch: requires positive grid and block sizes

__device__ int heuristic(int current, int goal) {
    return abs(current - goal);
}

__device__ void findNeighbors(int *neighbors, int idx, int gridSize) {
    neighbors[0] = idx - 1;
    neighbors[1] = idx + 1;
    neighbors[2] = idx - gridSize;
    neighbors[3] = idx + gridSize;
}

extern "C" __global__ void kernel_entry(int *distances, int *neighbors, int *openList, int goal, int gridSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridSize * gridSize) return;

    int currentDistance = distances[idx];
    int *currentNeighbors = &neighbors[idx * 4];

    findNeighbors(currentNeighbors, idx, gridSize);

    for (int i = 0; i < 4; ++i) {
        int neighbor = currentNeighbors[i];
        if (neighbor >= 0 && neighbor < gridSize * gridSize) {
            int newDistance = currentDistance + heuristic(neighbor, goal);
            if (newDistance < distances[neighbor]) {
                distances[neighbor] = newDistance;
                openList[neighbor] = 1;
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
