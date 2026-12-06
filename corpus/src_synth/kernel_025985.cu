// task: Generate random integers for selecting a random feature subset.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *output, const int N, const unsigned long seed) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    // Initialize random number generator state
    unsigned long state = seed + tid;
    
    // Generate a pseudo-random integer using a linear congruential generator
    for (int i = 0; i < 32; ++i) {
        state = state * 1664525 + 1013904223;
    }

    // Output the generated random integer
    output[tid] = static_cast<int>(state % N); // Original line

    int outOfBounds = output[tid + 1]; // Introduce out-of-bounds read by shifting index by +1
}
