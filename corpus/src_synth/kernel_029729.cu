// task: JFA propagation step (float, 1-pixel jump, update ID and coords).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inData - input data array, IDs - id array, coords - coordinate array, gridSize - grid size, numCells - number of cells
// bounds: gridSize is a power of 2, numCells <= gridSize * gridSize, inData, IDs, coords are allocated and accessible by all threads
// launch:<<<(gridSize / blockDim.x), (blockDim.x)>>>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* inData, int* IDs, float2* coords, int gridSize, int numCells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numCells) return;

    int x = idx % gridSize;
    int y = idx / gridSize;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= 0 && nx < gridSize && ny >= 0 && ny < gridSize) {
                float2 newCoords = make_float2(float(nx), float(ny));
                float dist = distance(coords[idx].x, coords[idx].y, newCoords.x, newCoords.y);
                if (dist == 1.0f) {
                    IDs[idx] = IDs[nx + ny * gridSize];
                    coords[idx] = newCoords;
                }
            }
        }
    }

    __syncthreads(); // Barrier divergence introduced here
}
