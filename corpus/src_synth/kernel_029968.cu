// task: Collect new boundary edges for a polygonal hole using atomic operations to a global list (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* indices, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size - 1) return; // Change to <= for out-of-bounds write

    // Example operation: collect boundary edges
    float edge = input[idx];
    atomicAdd(output, edge);

    // Collecting indices is not possible with atomic operations for floats
    // So we assume indices are collected separately and passed as a parameter array
}
