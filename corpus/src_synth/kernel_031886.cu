// task: Simulate emergency vehicle priority at intersections (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridIdx: index of the current grid block
// bounds: gridIdx >= 0, gridIdx < numBlocks
// launch: one block per grid

__device__ int calculatePriority(int param) {
    // Example priority calculation logic
    return param * 2;
}

extern "C" __global__ void kernel_entry(int* priorities, int numIntersections) {
    long long idx = blockIdx.x;  // each block processes one intersection

    if (idx >= numIntersections) {
        return;  // bounds check
    }

    priorities[idx] = calculatePriority(idx);  // Race condition here
}
