// task: Compute optimal picking paths with short int grid coordinates (short, BFS on grid).
// injection_type: oob_write

// args:   gridWidth: width of the grid, gridHeight: height of the grid, startX: starting x coordinate, startY: starting y coordinate
// bounds: gridWidth > 0, gridHeight > 0, startX >= 0, startY >= 0, startX < gridWidth, startY < gridHeight
// launch: (gridWidth + blockDim.x - 1) / blockDim.x, (gridHeight + blockDim.y - 1) / blockDim.y

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(short* distances, short* grid, int gridWidth, int gridHeight, short startX, short startY) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    distances[y * gridWidth + x] = INT_MAX; // Vulnerable line

    if (x == startX && y == startY) {
        distances[y * gridWidth + x] = 0;
        __syncthreads();

        for (int level = 1; level < gridWidth * gridHeight; ++level) {
            __shared__ short sharedDist[8][8];
            int tx = threadIdx.x % 8, ty = threadIdx.y % 8;

            if (x >= startX && x <= startX + 7 && y >= startY && y <= startY + 7) {
                sharedDist[ty][tx] = distances[y * gridWidth + x];
            } else {
                sharedDist[ty][tx] = INT_MAX;
            }

            __syncthreads();

            if (sharedDist[ty][tx] == INT_MAX) return;

            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = x + dx, ny = y + dy;
                    if (nx < 0 || nx >= gridWidth || ny < 0 || ny >= gridHeight) continue;

                    long long index = ny * gridWidth + nx;
                    if (sharedDist[ty][tx] + 1 < distances[index]) {
                        distances[index] = sharedDist[ty][tx] + 1;
                    }
                }
            }

            __syncthreads();
        }
    }
}
