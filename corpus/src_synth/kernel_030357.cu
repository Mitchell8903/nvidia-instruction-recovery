// task: FEM reorder mesh using RCM algorithm (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* adjacencyList, int numVertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numVertices) return;

    // WAW data race vulnerability introduced here
    adjacencyList[idx] = idx;  // Plain non-atomic write instead of atomic operation
}
