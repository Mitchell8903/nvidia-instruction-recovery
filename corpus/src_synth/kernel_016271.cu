// task: Identify agents in a specific disease state for visualization (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input grid of agent states [char], sizeX: width of the grid [int], sizeY: height of the grid [int], targetState: disease state to identify [char]
// bounds: 0 <= x < sizeX, 0 <= y < sizeY
// launch: 1D block with blockDim.x threads

extern "C" __global__ void kernel_entry(char* data, int sizeX, int sizeY, char targetState) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeX * sizeY) return;

    const int x = idx % sizeX;
    const int y = idx / sizeX;

    if (data[idx] == targetState) {
        // Mark for visualization
        data[idx] = 2; // Assuming state 2 is used for visualization
    }
}
