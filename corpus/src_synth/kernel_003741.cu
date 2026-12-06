// task: CC based on worklist algorithm (int component IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   worklist: input array of component IDs, size N
// bounds: N > 0
// launch: 1 block with N threads

__device__ void updateWorklist(int* __restrict__ worklist, int size) {
    const int tid = threadIdx.x;
    if (tid < size) {
        // Simple example operation: increment each component ID by 1
        worklist[tid] += 1; // Missing synchronization here
    }
}

extern "C" __global__ void kernel_entry(const int* __restrict__ inputWorklist, int* __restrict__ outputWorklist, int size) {
    updateWorklist((int*)outputWorklist, size);
}
