// task: Propagate 2D BML Traffic Model next state, handling traffic light intersections (simple grid rules).
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth: width of the grid in cells
//         gridHeight: height of the grid in cells
//         trafficGrid: input grid containing traffic values
//         nextTrafficGrid: output grid to store updated traffic values
// bounds: 0 <= x < gridWidth, 0 <= y < gridHeight
// launch: (gridWidth + blockDim.x - 1) / blockDim.x * ((gridHeight + blockDim.y - 1) / blockDim.y)
extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const char* trafficGrid, char* nextTrafficGrid) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    char current = trafficGrid[y * gridWidth + x];

    // Apply simple BML Traffic Model rules
    if (current == 'G') {
        nextTrafficGrid[y * gridWidth + x] = 'Y';
    } else if (current == 'Y') {
        nextTrafficGrid[y * gridWidth + x] = 'R';
    } else if (current == 'R') {
        nextTrafficGrid[y * gridWidth + x] = 'G';
    }
}
