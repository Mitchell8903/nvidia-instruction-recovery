// task: Graph betweenness centrality (float, calculate shortest path counts, part 2 accumulation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dists: input distance matrix; n: number of nodes
// bounds: dists is a square matrix of size n x n
// launch: 1 block per node, threads per block = 1
extern "C" __global__ void kernel_entry(float* dists, int n) {
    const int idx = blockIdx.x;
    if (idx >= n) return;

    for (int i = 0; i <= n; ++i) { // Change the loop upper-bound to one past the end
        if (i == idx || dists[idx * n + i] == INFINITY) continue;
        for (int j = 0; j < n; ++j) {
            if (j == idx || i == j || dists[i * n + j] == INFINITY) continue;
            if (dists[idx * n + j] > dists[idx * n + i] + dists[i * n + j]) {
                dists[idx * n + j] = dists[idx * n + i] + dists[i * n + j];
            }
        }
    }
}
