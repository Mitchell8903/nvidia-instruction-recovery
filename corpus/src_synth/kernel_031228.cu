// task: Check for invalid grid cells (int, flag calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   i: cell index, f: flag value, validCells: array of valid cell indices, nCells: number of cells
// bounds: i must be within [0, nCells)
// launch: gridDim.x * blockDim.x == nCells

extern "C" __global__ void kernel_entry(int* i, int* f, int* validCells, int nCells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nCells)) {
        return;
    }

    __shared__ int sharedValid[16];
    sharedValid[threadIdx.x] = 0;

    for (int j = 0; j <= nCells; ++j) { // Out-of-bounds write here
        if (i[j] == idx) {
            sharedValid[threadIdx.x] = f[j];
            break;
        }
    }

    __syncthreads();

    int flag = sharedValid[0];
    for (int k = 1; k < blockDim.x; ++k) {
        if (sharedValid[k] != flag) {
            flag = -1;
            break;
        }
    }

    f[idx] = flag;

    __syncthreads();
}
