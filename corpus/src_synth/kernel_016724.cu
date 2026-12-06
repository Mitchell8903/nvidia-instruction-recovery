// task: Implement `warp-level broadcast` of `long` earliest event time found within a block.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input array of long integers, N: number of elements in A
// bounds: N > 0, A is allocated and initialized on device
// launch: gridSize * blockSize = ceil(N / (blockSize * warpSize))

extern "C" __global__ void kernel_entry(long* A, long* result) {
    const int warpId = threadIdx.x / warpSize;
    const int laneId = threadIdx.x % warpSize;

    // Initialize the earliest event time to a large value
    long minTime = (laneId == 0) ? 9223372036854775807LL : A[threadIdx.x];

    // Remove the sync thread here to introduce a WAR race
    // __syncthreads();

    // Warp-level broadcast using shuffle operations
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        minTime = __shfl_down_sync(0xFFFFFFFF, minTime, offset);
    }

    if (laneId == 0) {
        result[warpId] = minTime;
    }
}
