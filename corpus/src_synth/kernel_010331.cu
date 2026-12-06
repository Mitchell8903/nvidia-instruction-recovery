// task: Perform backward induction step for American option using LSM (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* prices - input option prices, float* deltas - output delta values, int rows - number of rows, int cols - number of columns
// bounds: rows > 0, cols > 0, prices and deltas are allocated with sufficient space
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

extern "C" __global__ void kernel_entry(float* prices, float* deltas, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        // Perform backward induction step for American option using LSM
        // Example operation: update delta based on price change
        float new_price = prices[row * cols + col] - 0.1f; // Simplified example
        deltas[row * cols + col] = new_price / prices[row * cols + col]; // WAW race here
    }
}
