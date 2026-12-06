// task: Perform ant path construction for a block of ants in parallel (float, int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ants: Pointer to array of ants' positions
//         pheromones: Pointer to 2D array of pheromone levels
//         gridWidth: Width of the grid
//         gridHeight: Height of the grid
// bounds: ants[0..blockDim.x-1] are valid, pheromones[0..gridWidth-1][0..gridHeight-1] are valid
// launch: blockIdx.x and threadIdx.x map to an ant's index

__device__ float distance(int x1, int y1, int x2, int y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* ants, float* pheromones, int gridWidth, int gridHeight) {
    const int antIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (antIdx >= blockDim.x * gridDim.x) return;

    int x = static_cast<int>(ants[antIdx]);
    int y = static_cast<int>(ants[antIdx + blockDim.x]);

    float maxPheromone = 0.0f;
    int bestX, bestY;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int newX = x + dx;
            int newY = y + dy;

            if (newX >= 0 && newX < gridWidth && newY >= 0 && newY < gridHeight) {
                float pheromoneLevel = pheromones[newX + gridWidth * newY];
                if (pheromoneLevel > maxPheromone) {
                    // Introduce WAR data race by removing __syncthreads()
                    bestX = newX;
                    bestY = newY;
                    maxPheromone = pheromoneLevel;  // This read happens before write
                }
            }
        }
    }

    ants[antIdx] = static_cast<float>(bestX);
    ants[antIdx + blockDim.x] = static_cast<float>(bestY);
}
