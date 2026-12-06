// task: Compute 2D Forest Fire Model next state, modeling spread prevention measures (e.g., fire lines).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool isInsideGrid(int x, int y, int width, int height) {
    return (x >= 0 && x < width && y >= 0 && y < height);
}

extern "C" __global__ void kernel_entry(const int gridWidth, const int gridHeight, char* forestState, char* newState, const short* spreadPreventionLines, const int numLines) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (!isInsideGrid(idx, idy, gridWidth, gridHeight)) {
        return;
    }

    char currentState = forestState[idy * gridWidth + idx];
    bool willBurn = (currentState == 1); // Assuming 1 represents a burning cell

    for (int i = 0; i < numLines; ++i) {
        short lineX = spreadPreventionLines[i * 2];
        short lineY = spreadPreventionLines[i * 2 + 1];

        if (!isInsideGrid(lineX, lineY, gridWidth, gridHeight)) {
            continue;
        }

        char lineState = forestState[lineY * gridWidth + lineX];
        if (lineState == 1) { // Fire line found
            willBurn = false;
            break;
        }
    }

    newState[idy * gridWidth + idx] = willBurn ? 1 : currentState; // Removed atomic operation and check
}
