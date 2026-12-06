// task: Calculate visit counts for MCTS nodes along a path (int, atomic_add)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   node_ids: Array of node IDs along the path [N]
// bounds: N <= 1024, node_ids[i] is in [0, M)
// launch: <<<grid_size, block_size>>> with grid_size * block_size >= N

__device__ __forceinline__ void atomic_add(int* addr, int delta) {
    unsigned long long old, assumed;
    do {
        old = *(unsigned long long*)addr;
        assumed = old + (unsigned long long)delta;
    } while (!atomicCAS((unsigned long long*)addr, old, assumed));
}

extern "C" __global__ void kernel_entry(int* node_ids, int N, int* visit_counts, int M) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        if (tid % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        atomic_add(&visit_counts[node_ids[tid]], 1);
    }
}
