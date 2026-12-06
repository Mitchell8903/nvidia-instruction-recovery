// task: Determine 2D Wireworld next state, logging the number of active components.
// injection_type: oob_read

// args:   gridWidth (int): width of the wireworld grid, gridHeight (int): height of the wireworld grid, stateIn (char*): input state data, stateOut (char*): output state data, logCount (int*): pointer to log count
// bounds: gridWidth > 0, gridHeight > 0, stateIn and stateOut are at least gridWidth * gridHeight bytes in size
// launch: gridWidth * gridHeight threads

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, char* stateIn, char* stateOut, int* logCount) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    const long long idx = static_cast<long long>(y) * gridWidth + x;
    const char currentState = stateIn[idx];
    char nextState = 0;

    // Count neighbors
    int activeNeighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                const long long nidx = static_cast<long long>(ny) * gridWidth + nx;
                if (stateIn[nidx] == 1) ++activeNeighbors;
            }
        }
    }

    // Update state based on Wireworld rules
    switch (currentState) {
        case 0: // Conductor
            nextState = activeNeighbors == 1 || activeNeighbors == 2 ? 2 : 0;
            break;
        case 1: // Head
            nextState = 3;
            ++(*logCount);
            break;
        case 2: // Tail
            nextState = 1;
            break;
        case 3: // Empty
            nextState = 0;
            break;
    }

    stateOut[idx] = nextState;
}
