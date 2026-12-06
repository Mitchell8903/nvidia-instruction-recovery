// task: Generate edge-collapse graph for hierarchical LOD (uint, atomic append)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_THREADS 256

__device__ void safeAtomicAdd(uint* dest, uint value) {
    unsigned int old = *dest;
    unsigned int assumed;

    do {
        assumed = old;
        old = atomicCAS(dest, assumed, assumed + value);
    } while (assumed != old);
}

extern "C" __global__ void kernel_entry(uint* edges, uint* edge_count, uint num_edges) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = gridDim.x * blockDim.x;

    for (uint i = bid; i < num_edges; i += total_threads) {
        if (i >= num_edges) break;

        uint edge_index = edges[i];
        __syncthreads(); // Remove this barrier
        safeAtomicAdd(&edge_count[edge_index], 1);
    }
}
