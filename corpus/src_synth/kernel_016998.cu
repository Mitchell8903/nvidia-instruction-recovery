// task: Simulate 1D ECA Rule 178 next state for `int8` cells with periodic boundaries, using `short` for state representation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cells: input cells, size: number of cells, state: state representation
// bounds: none
// launch: grid-stride loop with periodic boundaries

extern "C" __global__ void kernel_entry(short* cells, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int left = (idx - 1 + size) % size;
    int right = (idx + 1) % size;

    short newState = (cells[left] & 0x01) << 2 |
                      (cells[idx] & 0x03) << 1 |
                      (cells[right] & 0x03);

    __shared__ short sharedCells[512];
    sharedCells[threadIdx.x] = newState;
    __syncthreads();

    cells[idx + 1] = sharedCells[(threadIdx.x + 1) % blockDim.x]; // OOB WRITE
}
