// task: Propagate 2D BML Traffic Model next state, collecting statistics on jam formation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridWidth - width of the 2D grid
//        gridHeight - height of the 2D grid
//        traffic - input traffic grid, size [gridWidth * gridHeight]
//        nextTraffic - output next state traffic grid, size [gridWidth * gridHeight]
//        jamCount - output jam formation statistics, size [1]
// bounds: gridWidth and gridHeight are positive integers
// launch: gridDim.x = (gridWidth + blockDim.x - 1) / blockDim.x
//         gridDim.y = (gridHeight + blockDim.y - 1) / blockDim.y
//         blockDim.x and blockDim.y are positive integers

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const float* traffic, float* nextTraffic, unsigned long long* jamCount) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridWidth || idy >= gridHeight) return;

    int currentIdx = idy * gridWidth + idx;
    float currentState = traffic[currentIdx];

    // Calculate next state based on BML Traffic Model
    float nextState = 0.0f;
    if (currentState > 0.5f) {
        nextState = currentState * 0.9f;
        if (nextState < 0.1f) nextState = 0.0f;
    } else {
        nextState = currentState * 1.1f;
        if (nextState > 1.0f) nextState = 1.0f;
    }

    // Remove __syncthreads() to introduce RAW race
    // __syncthreads();

    // Update next traffic state
    nextTraffic[currentIdx] = nextState;

    // Collect jam formation statistics
    if (currentState - nextState >= 0.5f && currentState < 1.0f) {
        atomicAdd(jamCount, 1ULL);
    }
}
