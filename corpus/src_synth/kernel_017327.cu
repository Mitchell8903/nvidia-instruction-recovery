// task: Initialize global memory arrays to zero (int array, size_bytes, memset equivalent)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* array, int size_bytes) {
    // Convert byte offset to index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size_bytes / sizeof(int)) return;

    // Initialize element to zero with oob write vulnerability
    array[idx] = 0;  // Remove the bounds check
}
