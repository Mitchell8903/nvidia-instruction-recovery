// task: Apply a custom crossover operator to int8 binary strings.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* parent1, const char* parent2,
    char* child, int length) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Ensure bounds
    int byteIdx = idx / 8;
    int bitIdx = idx % 8;
    unsigned char b1 = parent1[byteIdx];
    unsigned char b2 = parent2[byteIdx];

    // Apply custom crossover operator: bitwise XOR
    unsigned char c = b1 ^ b2;

    // Store the result in child
    child[byteIdx] |= (c & (1 << bitIdx)) ? (1 << bitIdx) : 0;
}
