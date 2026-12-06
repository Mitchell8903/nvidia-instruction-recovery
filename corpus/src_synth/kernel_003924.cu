// task: Graph coloring using a Bipartite Matching approach (int colors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of nodes, edges - array of edge indices (u, v), colors - output array for node colors
// bounds: n > 0, edges contains valid node indices, colors has enough space for n elements
// launch: grid stride loop with block size (256)
extern "C" __global__ void kernel_entry(int n, int* edges, int* colors) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int max_threads = blockDim.x;
    long long idx = static_cast<long long>(bid) * max_threads + tid;

    if (idx >= n) return;

    // Initialize color to -1 (unassigned)
    colors[idx] = -1;

    if (tid < 256) { __syncthreads(); }
}
