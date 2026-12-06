// task: Determine 2D Wireworld next state, outputting the next state and total count of electron tails.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid
//         gridHeight - height of the grid
//         currentState - pointer to the current state of the grid
//         nextState - pointer to the next state of the grid
// bounds: gridWidth and gridHeight are positive integers
// launch: block size must be at least 1x1, grid dimensions should match input dimensions

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, char* currentState, char* nextState) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    const long long index = y * gridWidth + x;
    const char cell = currentState[index];

    switch (cell) {
        case 0: // empty
            nextState[index] = 0;
            break;
        case 1: // head of electron tail
            if ((currentState[(y - 1) % gridHeight * gridWidth + x] == 3) ||
                (currentState[(y + 1) % gridHeight * gridWidth + x] == 3) ||
                (currentState[y * gridWidth + (x - 1) % gridWidth] == 3) ||
                (currentState[y * gridWidth + (x + 1) % gridWidth] == 3)) {
                nextState[index] = 2;
            } else {
                nextState[index] = 0;
            }
            break;
        case 2: // electron tail
            nextState[index] = 3;
            break;
        case 3: // conductor
            nextState[index] = (currentState[(y - 1) % gridHeight * gridWidth + x] == 1 ||
                               currentState[(y + 1) % gridHeight * gridWidth + x] == 1 ||
                               currentState[y * gridWidth + (x - 1) % gridWidth] == 1 ||
                               currentState[y * gridWidth + (x + 1) % gridWidth] == 1) ? 3 : 0;
            break;
    }
}
