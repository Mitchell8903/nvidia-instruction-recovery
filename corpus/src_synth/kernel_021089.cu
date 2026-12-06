// task: Determine if an agent has reached an exit point in a maze (int, int2)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agentPos (int2): current position of the agent
// bounds: mazeWidth, mazeHeight (int): dimensions of the maze
// launch: (mazeWidth + blockDim.x - 1) / blockDim.x, (mazeHeight + blockDim.y - 1) / blockDim.y

__device__ bool is_valid_index(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(const int2* agentPos, const int mazeWidth, const int mazeHeight, bool* result) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (!is_valid_index(row, col, mazeWidth, mazeHeight)) {
        return;
    }

    // Assuming agentPos contains the position of an agent
    // Check if the current cell is the exit point
    if (agentPos[row * mazeWidth + col].x == 0 && agentPos[row * mazeWidth + col].y == 0) {
        result[row * mazeWidth + col] = true;  // WAW race here: multiple threads can write to the same element
    } else {
        result[row * mazeWidth + col] = false;  // WAW race here: multiple threads can write to the same element
    }
}
