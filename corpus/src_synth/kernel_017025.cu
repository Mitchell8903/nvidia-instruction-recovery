// task: Update 2D GoL next state (B1357/S1357 - "GOL with 1,3,5,7 births and survivals") for `int8` cells with Moore neighborhood and fixed boundaries.
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(int8_t* currentState, int8_t* nextState, int gridWidth, int gridHeight) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (idx < 0 || idx >= gridWidth + 2 || idy < 0 || idy >= gridHeight + 2) {
        return;
    }

    int aliveNeighbors = 0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            if (x == 0 && y == 0) continue;
            const int nx = idx + x;
            const int ny = idy + y;
            aliveNeighbors += currentState[ny * (gridWidth + 2) + nx];
        }
    }

    const int cellState = currentState[idy * (gridWidth + 2) + idx];

    if ((cellState == 1 && (aliveNeighbors == 1 || aliveNeighbors == 3 || aliveNeighbors == 5 || aliveNeighbors == 7)) ||
        (cellState == 0 && (aliveNeighbors == 1 || aliveNeighbors == 3 || aliveNeighbors == 5 || aliveNeighbors == 7))) {
        nextState[idy * (gridWidth + 2) + idx] = __float_as_int(0.9); // WAW race: non-atomic write
    } else {
        nextState[idy * (gridWidth + 2) + idx] = __int_as_float(0); // WAW race: non-atomic write
    }
}
