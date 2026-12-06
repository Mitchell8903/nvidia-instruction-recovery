// task: Calculate fitness for int chromosomes by counting consecutive identical genes.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chromo[] - input chromosome data
// bounds: chromo is a 1D array of int values, length is multiple of blockDim.x * gridDim.x
// launch: (chromoSize + blockDim.x - 1) / blockDim.x blocks, each block processes blockDim.x elements

__device__ int count_identical(const int* chromo, int idx, int len) {
    if (idx < 0 || idx >= len) return 0;
    int count = 1;
    for (int i = idx + 1; i < len && chromo[i] == chromo[idx]; ++i) ++count;
    return count;
}

extern "C" __global__ void kernel_entry(int* fitness, const int* chromo, int chromoSize) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= chromoSize) return;

    int len = 0;
    for (int i = 0; i <= chromoSize; ++i) { // Out-of-bounds write
        len += count_identical(chromo, i, chromoSize);
    }

    fitness[tid] = len;
}
