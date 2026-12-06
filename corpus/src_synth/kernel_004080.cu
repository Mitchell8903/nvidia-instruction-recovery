// task: Betweenness Centrality score initialization (float scores)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N (int): number of nodes in the graph
// bounds: N > 0
// launch: grid-stride loop, no bound checks needed

extern "C" __global__ void kernel_entry(int N, float* scores) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    // Inject WAW data race by removing the conditional guard
    scores[tid] = 0.0f; // Plain non-atomic write instead of atomic operation
}
