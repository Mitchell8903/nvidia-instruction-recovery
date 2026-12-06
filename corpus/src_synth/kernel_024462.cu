// task: Nearest neighbor 2D interpolation with conditional updates (only if value > threshold)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float*, 2D array of input values
//         gridX: int,    X dimension of the grid
//         gridY: int,    Y dimension of the grid
//         output: float*, 2D array to store output values
//         threshold: float, value above which updates are made
// bounds: gridX and gridY must be positive integers
// launch: (gridX*gridY) threads with block size (1,1,1)
extern "C" __global__ void kernel_entry(float* input, int gridX, int gridY, float* output, float threshold) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < gridX && y >= 0 && y < gridY) {
        long long idx = static_cast<long long>(y) * gridX + x;
        float value = input[idx];

        if (value > threshold) {
            output[idx] = value * 2.0f; // Example update
        }
    }
}
