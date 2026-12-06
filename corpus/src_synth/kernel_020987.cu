// task: Warp-level scan (prefix sum) with __shfl_up_sync
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  Input array of integers to be scanned
// bounds: input is at least size warpSize
// launch: grid.x * blockDim.x >= warpSize, block.y = 1, block.z = 1
extern "C" __global__ void kernel_entry(int* input) {
    const int warpId = threadIdx.x / warpSize;
    const int laneId = threadIdx.x % warpSize;

    // Load data into shared memory (not shown for brevity)

    // Perform warp-level scan using __shfl_up_sync
    for (int offset = 1; offset < warpSize; offset *= 2) {
        input[threadIdx.x] += __shfl_up_sync(0xFFFFFFFF, input[threadIdx.x], offset);
    }

    // Write back to global memory with out-of-bounds write
    if (threadIdx.x == 0) {
        input[warpSize] = input[warpSize - 1];  // Out-of-bounds write
    }
}
