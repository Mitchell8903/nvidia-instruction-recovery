// task: Atomically toggle `bool` status of a `int` resource in a bitfield (atomic AND/OR)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* bitfield, int index) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __syncthreads();

    // Ensure the index is within bounds
    if (index < 0 || index > 31) return; // Assuming a 32-bit integer for simplicity

    // Toggle the bit at the given index
    int mask = 1 << index;
    atomicAnd(bitfield + idx, ~mask); // Clear the bit
    atomicOr(bitfield + idx, mask);   // Set the bit

    __syncthreads();
}
