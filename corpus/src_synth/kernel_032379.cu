// task: Calculate supplier onboarding progress (int, aggregate checklist items, bitwise flags).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   checklistItems: array of int, each bit represents a task completion status
// bounds: checklistItems is at least size 'numItems'
// launch: 1D block and grid sizes must be multiples of the number of items per thread
extern "C" __global__ void kernel_entry(int* checklistItems, int numItems) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numItems) return;

    // Aggregate checklist items
    int aggregated = 0;
    for (int i = 0; i < sizeof(int) * 8; ++i) {
        if ((checklistItems[idx] & (1 << i)) != 0) {
            aggregated |= (1 << i);
        }
    }

    // Store the result back
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    checklistItems[idx] = aggregated;
}
