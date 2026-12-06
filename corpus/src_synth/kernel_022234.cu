// task: Segmented crossover on float chromosomes, swapping entire segments based on a mask.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src (input chromosomes), dst (output chromosomes), mask (segment swap mask), len (length of each chromosome)
// bounds: src and dst must be at least len floats long, mask must be len-1 booleans long
// launch: grid stride loop, one thread per element except the last segment which is handled by the previous thread

extern "C" __global__ void kernel_entry(float* src, float* dst, bool* mask, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len - 1) return;

    // Load indices safely
    int i = idx;
    int j = mask[i] ? i + 1 : i;

    // Perform bounds check for segment swapping
    if (j < len && j != i + 1) {
        __syncthreads(); // Ensure all threads are ready to swap

        // Swap segments with WAW data race vulnerability
        src[j] = src[idx]; // Non-atomic write instead of atomic operation

        __syncthreads(); // Ensure the swap is complete before proceeding
    }
}
