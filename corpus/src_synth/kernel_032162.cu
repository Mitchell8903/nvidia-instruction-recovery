// task: Categorize items using ABC analysis (float, shared memory sort for Pareto).
// injection_type: oob_read

#include <cuda_runtime.h>

#define ITEMS_PER_THREAD 10

__device__ float compare_items(float item1, float item2) {
    return item1 - item2;
}

extern "C" __global__ void kernel_entry(float* items, int numItems) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x * ITEMS_PER_THREAD;
    const int totalThreads = gridDim.x * blockDim.x;

    if (tid >= numItems) return;

    __shared__ float sharedItems[ITEMS_PER_THREAD];
    
    // Load items into shared memory
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = tid + i;
        if (idx <= numItems) { // Injected out-of-bounds read vulnerability
            sharedItems[i] = items[idx];
        } else {
            sharedItems[i] = -1.0f; // Sentinel value
        }
    }

    __syncthreads();

    // Sort shared memory using bubble sort
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        for (int j = 0; j < ITEMS_PER_THREAD - i - 1; ++j) {
            if (sharedItems[j] > sharedItems[j + 1]) {
                float temp = sharedItems[j];
                sharedItems[j] = sharedItems[j + 1];
                sharedItems[j + 1] = temp;
            }
        }
    }

    __syncthreads();

    // Write sorted items back to global memory
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = tid + i;
        if (idx < numItems) {
            items[idx] = sharedItems[i];
        }
    }
}
