// task: Update 2D Conway's Game of Life next state for int8 cells with Moore neighborhood and fixed boundaries using shared memory tiling.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridWidth: width of the game board, gridHeight: height of the game board, input: pointer to input data, output: pointer to output data
// bounds: gridWidth and gridHeight are positive integers; input and output are pointers to int8_t arrays with dimensions [gridHeight][gridWidth]
// launch: 1D block size (blockSizeX * blockSizeY) should divide both gridWidth and gridHeight

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const int8_t* input, int8_t* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    __shared__ int8_t sharedData[32][32];

    // Load data into shared memory
    int sx = threadIdx.x + 15;  // Adjusted for boundary handling
    int sy = threadIdx.y + 15;
    if (sx < 32 && sy < 32) {
        int i = y * gridWidth + x;
        sharedData[sy][sx] = input[i];
    }
    __syncthreads();

    // Calculate neighbors
    int aliveNeighbors = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                aliveNeighbors += sharedData[15 + ny][15 + nx];
            }
        }
    }

    // Apply rules
    int currentState = sharedData[16][16];
    if (currentState == 1 && (aliveNeighbors < 2 || aliveNeighbors > 3)) {
        output[y * gridWidth + x] = 0;  // Out-of-bounds write here: output[(y+1) * gridWidth + x]
    } else if (currentState == 0 && aliveNeighbors == 3) {
        output[y * gridWidth + x] = 1;
    } else {
        output[y * gridWidth + x] = currentState;
    }
}
