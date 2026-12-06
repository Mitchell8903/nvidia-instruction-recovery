// task: Parallel construction of an LCP array from a suffix array (int, specific step)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* suffixArray, int* lcpArray, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreads = blockDim.x;
    const int numBlocks = gridDim.x;

    // Calculate the starting index for this thread
    long long globalIndex = (long long)bid * numThreads + tid;

    if (globalIndex >= n - 1) {
        return; // Out of bounds
    }

    int i = suffixArray[globalIndex];
    int j = suffixArray[globalIndex + 1];
    int k = 0;

    if (tid < numThreads / 2) { // Divergent barrier
        __syncthreads();
    }

    while (i + k < n && j + k < n && suffixArray[i + k] == suffixArray[j + k]) {
        ++k;
    }

    lcpArray[globalIndex] = k;
}
