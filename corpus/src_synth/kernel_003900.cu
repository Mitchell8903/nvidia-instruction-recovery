// task: Triangle counting with `atomicAdd` for total count (int count)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* edges, int edgeCount, char* degrees, int* count) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= edgeCount) return;

    int u = edges[tid * 2];
    int v = edges[tid * 2 + 1];

    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(count, degrees[u] * degrees[v]);
    }
}
