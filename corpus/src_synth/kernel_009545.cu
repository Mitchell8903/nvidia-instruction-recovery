// task: Generate bitmasks representing PTM combinations (int, bit manipulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int* inputs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int input = inputs[idx];
    int bitmask = 0;

    // Example: Generate bitmasks for PTM combinations based on the input value
    if ((input & 1) != 0) bitmask |= 1 << 0;  // Set bit 0 if input is odd
    if ((input & 2) == 0) bitmask |= 1 << 1;  // Set bit 1 if input is even

    if (threadIdx.x < n / 2) { __syncthreads(); }  // Introduce divergence at the barrier

    output[idx] = static_cast<char>(bitmask);
}
