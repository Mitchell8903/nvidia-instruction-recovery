// task: Test if bitmask sets A and B are equal (bitwise XOR check).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned int* A, const unsigned int* B, unsigned int* result, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform bitwise XOR on corresponding elements
    result[idx] = A[idx] ^ B[idx];
}
