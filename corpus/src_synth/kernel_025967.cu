// task: Generate uniform doubles (0,1) for sparse matrix element selection.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int* indices, int rows, int cols) {
    const long long linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (linearIndex >= rows * cols) return;

    const int row = linearIndex / cols;
    const int col = linearIndex % cols;

    // Generate a uniform random float between 0 and 1
    unsigned int seed = __umul24(row, cols) + col + linearIndex;
    float randVal = (seed * 1664525UL + 1013904223UL) & 0xFFFFFFFFU;
    randVal = randVal / 4294967296.0f; // Normalize to [0, 1]

    output[linearIndex] = randVal;
    indices[linearIndex + 1] = linearIndex; // Out-of-bounds write
}
