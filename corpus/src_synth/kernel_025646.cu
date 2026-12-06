// task: Shuffle elements within a tensor (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Generate a random index to swap with
    unsigned seed = blockIdx.x * blockDim.x + threadIdx.x;
    seed = seed * 1664525 + 1013904223; // Simple LCG for pseudo-randomness
    int swap_idx = seed % N;

    // Swap elements
    if (tid == 0) {
        float temp = input[idx];
        input[idx] = input[swap_idx]; // OOB WRITE HERE: should be input[idx + 1]
        input[swap_idx] = temp;
    }
}
