// task: Generate random floats (0,1) and use texture memory for lookup table sampling.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float* lookupTable, int numElements) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numElements) return;

    // Generate random seed based on thread ID
    unsigned int seed = tid ^ clock64();

    // Generate random number using Park-Miller algorithm
    float randNum;
    do {
        seed = seed * 1664525ULL + 1013904223ULL;
        randNum = static_cast<float>(seed) / 4294967295.0f; // Normalize to [0, 1)
    } while (randNum == 0.0f); // Ensure non-zero value

    // Sample from lookup table
    int index = __float2int_rn(randNum * (numElements - 1));
    output[tid] = lookupTable[index + 1]; // Out-of-bounds read: shift index by +1
}
