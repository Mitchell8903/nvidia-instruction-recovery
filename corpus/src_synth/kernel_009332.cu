// task: Merge adjacent genomic intervals using a block-wise approach.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* intervals, int* mergedCounts, int numIntervals) {
    __shared__ char sharedMem[1024];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < numIntervals && i + 1 < numIntervals) {
        // Bounds check
        if (intervals[i * 8] == intervals[(i + 1) * 8]) { // Assuming intervals are stored as [start, end]
            sharedMem[tid] = intervals[i * 8];
            __syncthreads();
            if (tid == 0) {
                mergedCounts[blockIdx.x] += 1;
            }
        } else {
            sharedMem[tid] = intervals[i * 8];
        }
    }

    // Introduce OOB read
    int oobValue = intervals[(i + 1) * 8]; // Out-of-bounds read

    __syncthreads();
}
