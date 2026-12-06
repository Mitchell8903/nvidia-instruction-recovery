// task: Update MCTS selection counts using __ballot_sync for active threads (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int atomicAddInt(int* address, int val) {
    return atomicAdd(address, val);
}

extern "C" __global__ void kernel_entry(
    int* selectionCounts,
    unsigned char* activeThreads,
    int treeNodes,
    int batchSize
) {
    long long tid = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (tid >= treeNodes) return;

    unsigned int mask = __ballot_sync(0xFFFFFFFF, activeThreads[tid]);

    if (__ffs(mask) - 1 == threadIdx.x % 32) {
        atomicAddInt(&selectionCounts[tid], 1); // OOB WRITE HERE
    }

    __syncthreads();
}
