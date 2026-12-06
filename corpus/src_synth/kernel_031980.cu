// task: Simulate parking search behavior (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid
// bounds: 0 <= x < gridWidth, y >= 0
// launch: 1D grid, linear index

__device__ int isSpotAvailable(int* spots, int idx) {
    return spots[idx] == 0;
}

extern "C" __global__ void kernel_entry(int* spots, int* results, int gridWidth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridWidth) return;

    int result = isSpotAvailable(spots, idx);
    results[idx] = result;
}
