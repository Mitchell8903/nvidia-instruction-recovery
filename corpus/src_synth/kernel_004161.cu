// task: Random edge sampling from a graph (int edge_idx)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edge_idx: pointer to array of edges (int)
// bounds: edge_idx points to valid memory, indices are within [0, N-1]
// launch: grid-stride loop with 1D block

extern "C" __global__ void kernel_entry(int* edge_idx, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Ensure bounds
    if (edge_idx[idx] < 0 || edge_idx[idx] >= N) return;

    // Perform operation here, e.g., mark the edge as sampled
    edge_idx[idx] = -edge_idx[idx];
}
