// task: Check bounds for agent movement in a 3D grid (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - current position of the agent as an int[3]
//        gridSize - size of the grid as an int[3]
// bounds: pos[i] is within [0, gridSize[i]-1] for i in [0, 2]
// launch: gridSize is a positive integer array with 3 elements

__device__ bool isValidMove(int* pos, int* gridSize) {
    for (int d = 0; d < 3; ++d) {
        if (pos[d] < 0 || pos[d] >= gridSize[d]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* pos, int* newPos, int* gridSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        if (!isValidMove(newPos, gridSize)) { // Remove syncthreads here
            newPos[idx] = pos[idx]; // Revert to old position on invalid move
        }
        newPos[idx] = pos[idx];
    }
}
