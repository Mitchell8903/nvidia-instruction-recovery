// task: Perform a parallel prefix sum on sparse matrix row pointers (int, warp-level scan)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rowPtrs, int* prefixSum) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warpId = tid / 32;
    const int laneId = tid % 32;

    // Load shared memory
    __shared__ int sdata[32];
    if (tid < rowPtrs[bid + 1] - rowPtrs[bid]) {
        sdata[laneId] = rowPtrs[bid] + laneId;
    } else {
        sdata[laneId] = 0; // Initialize unused lanes
    }
    __syncthreads();

    // Warp-level scan
    for (int offset = 1; offset < 32; offset *= 2) {
        int val = __shfl_up_sync(0xFFFFFFFF, sdata[laneId], offset);
        if (laneId >= offset) {
            sdata[laneId] += val;
        }
    }

    // Write result back to global memory
    if (tid < rowPtrs[bid + 1] - rowPtrs[bid]) {
        prefixSum[sdata[laneId]] = rowPtrs[bid] + laneId; // WAW race introduced here
    }
}
