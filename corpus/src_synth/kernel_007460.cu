// task: Apply a custom non-reflecting boundary condition for acoustic waves (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data:       [input/output] - array of acoustic wave data
// bounds: gridWidth:  [constant] - width of the grid in x direction
//         gridHeight: [constant] - height of the grid in y direction
// launch: (gridWidth, gridHeight) with shared memory size equal to gridWidth * sizeof(float)

__device__ float customBoundary(float value, int index, int gridSize) {
    if (index < 0 || index >= gridSize) {
        return 0.0f;
    }
    return value;
}

extern "C" __global__ void kernel_entry(float* data, const int gridWidth, const int gridHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    const int idx = y * gridWidth + x;

    // Custom boundary condition
    if (threadIdx.x < 16) {
        data[idx] = customBoundary(data[idx], idx, gridWidth);
    }
}
