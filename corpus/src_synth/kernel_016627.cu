// task: Consolidate `long` event timestamps from multiple blocks into a single global sorted list (merge sort variant).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long* timestamps, long* offsets, int numBlocks) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    __shared__ long sharedMem[256];

    // Load data into shared memory
    if (tid < 256 && bid * 256 + tid < numBlocks) {
        sharedMem[tid] = timestamps[bid * 256 + tid];
    }
    __syncthreads();

    // Merge sort within block
    for (int s = 1; s < 256; s *= 2) {
        if (tid >= s && tid - s < 256) {
            if (sharedMem[tid] < sharedMem[tid - s]) {
                long temp = sharedMem[tid];
                sharedMem[tid] = sharedMem[tid - s];
                sharedMem[tid - s] = temp;
            }
        }
        __syncthreads();
    }

    // Write back sorted data
    if (tid < 256 && bid * 256 + tid < numBlocks) {
        timestamps[bid * 256 + tid] = sharedMem[tid];
    }
}
