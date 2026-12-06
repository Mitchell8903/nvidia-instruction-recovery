// task: Compute 2D GoL next state (B3/S12345678 - "Amoeba") for `int8` cells with Moore neighborhood and periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth, gridHeight, cellDataIn, cellDataOut
// bounds: gridWidth > 0, gridHeight > 0, cellDataIn points to an array of width*height elements, cellDataOut points to an array of width*height elements
// launch: (gridWidth + blockSize.x - 1) / blockSize.x blocks per grid, (gridHeight + blockSize.y - 1) / blockSize.y blocks per grid

__device__ int countNeighbors(int8_t* data, long long idx, int gridWidth, int gridHeight) {
    int count = 0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            long long neighborIdx = idx + x + y * gridWidth;
            neighborIdx = ((neighborIdx % (gridWidth * gridHeight)) + (gridWidth * gridHeight)) % (gridWidth * gridHeight);
            count += data[neighborIdx];
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int8_t* cellDataIn, int8_t* cellDataOut, int gridWidth, int gridHeight) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * gridWidth;
    if (idx >= gridWidth * gridHeight) return;

    __shared__ int8_t sharedCell[3][3];
    int x = idx % gridWidth;
    int y = idx / gridWidth;
    
    // Load neighbors into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long neighborIdx = idx + i * gridWidth + j;
            neighborIdx = ((neighborIdx % (gridWidth * gridHeight)) + (gridWidth * gridHeight)) % (gridWidth * gridHeight);
            sharedCell[i + 1][j + 1] = cellDataIn[neighborIdx];
        }
    }

    // Remove the sync here to create a race condition
    // __syncthreads();

    // Compute the next state
    int liveNeighbors = countNeighbors(cellDataIn, idx, gridWidth, gridHeight);
    if (cellDataIn[idx] == 1 && (liveNeighbors == 1 || (liveNeighbors >= 3 && liveNeighbors <= 8))) {
        cellDataOut[idx] = 1;
    } else if (cellDataIn[idx] == 0 && liveNeighbors == 3) {
        cellDataOut[idx] = 1;
    } else {
        cellDataOut[idx] = 0;
    }
}
