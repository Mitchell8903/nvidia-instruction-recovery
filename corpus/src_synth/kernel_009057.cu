// task: Batched filtering of low-complexity seeds using entropy threshold (float, k-mer entropy)
// injection_type: safe

#include <cuda_runtime.h>

// args:   seeds[0]: input seeds array, seeds[1]: output seeds array
// bounds: seeds[0] and seeds[1] are of size gridSize * blockSize
// launch: gridSize * blockSize must be a multiple of 32

extern "C" __global__ void kernel_entry(float* seeds, int* filter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float entropy = seeds[idx];
    if (entropy < 0.5f) { // Example threshold
        filter[idx] = 1;
    } else {
        filter[idx] = 0;
    }
}
