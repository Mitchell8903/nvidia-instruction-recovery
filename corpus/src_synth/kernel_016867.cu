// task: Determine 2D Totalistic CA next state for int8 cells with Moore neighborhood and periodic boundaries, using an array of rule thresholds.
// injection_type: safe

// args:   gridWidth: int, gridHeight: int, stateIn: char*, ruleThresholds: short*, stateOut: char*
// bounds: 1 <= gridWidth, gridHeight <= 2^31-1
// launch: gridWidth x gridHeight

#include <cuda_runtime.h>

__device__ bool isValidIndex(int width, int height, int x, int y) {
    return (x >= 0 && x < width && y >= 0 && y < height);
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, char* stateIn, short* ruleThresholds, char* stateOut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (!isValidIndex(gridWidth, gridHeight, idx, idy)) return;

    long long offset = (long long)idy * gridWidth + idx;
    char cellState = stateIn[offset];

    int liveNeighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = idx + dx, ny = idy + dy;
            if (isValidIndex(gridWidth, gridHeight, nx, ny)) {
                liveNeighbors += stateIn[ny * gridWidth + nx];
            } else {
                // Handle periodic boundaries
                long long wrapX = (nx + gridWidth) % gridWidth;
                long long wrapY = (ny + gridHeight) % gridHeight;
                liveNeighbors += stateIn[wrapY * gridWidth + wrapX];
            }
        }
    }

    if (cellState == 0 && liveNeighbors >= ruleThresholds[liveNeighbors]) {
        stateOut[offset] = 1;
    } else if (cellState == 1 && !(liveNeighbors >= ruleThresholds[liveNeighbors])) {
        stateOut[offset] = 0;
    }
}
