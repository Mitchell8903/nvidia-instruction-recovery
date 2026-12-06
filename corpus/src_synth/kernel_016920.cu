// task: Update 2D Lenia next state for `float` cells, where kernel parameters vary spatially (pre-computed).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cellGrid: pointer to 2D cell grid (float), width: grid width, height: grid height
// bounds: valid indices are within [0, width) x [0, height)
// launch: 1D block with blockDim.x threads

extern "C" __global__ void kernel_entry(float* cellGrid, int width, int height, float* params) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        // Example: update cell state based on a simple rule
        float param = params[idx]; // Assume params are pre-computed and stored in global memory
        float newState = cellGrid[idx + 1] + param * (1.0f - 2.0f * cellGrid[idx]); // oob_read
        newState = fminf(fmaxf(newState, 0.0f), 1.0f); // Clamp between 0 and 1

        cellGrid[idx] = newState;
    }
}
