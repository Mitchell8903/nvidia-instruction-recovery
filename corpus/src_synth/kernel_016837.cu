// task: Simulate 1D ECA Rule 30 next state for int8 cells with periodic boundaries, in-place update.
// injection_type: safe

// args:   input: pointer to input array of size gridSize, output: same as input, gridSize: number of cells, cellSize: size of each cell (1 for int8)
// bounds: input and output arrays are of equal size, gridSize > 0, cellSize = 1
// launch: blockSize >= gridSize, gridDim = 1

#include <cuda_runtime.h>

__device__ __forceinline__ char updateCell(char* input, long long idx, int gridSize) {
    long long prev = (idx + gridSize - 1) % gridSize;
    long long next = (idx + 1) % gridSize;
    return (input[prev] & 0x1) ^ ((input[idx] & 0x1) << 1) ^ ((input[next] & 0x1) >> 1);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int gridSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridSize) {
        output[idx] = updateCell(input, idx, gridSize);
    }
}
