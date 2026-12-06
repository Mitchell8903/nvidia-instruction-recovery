// task: Compute shortest path in a dense graph using Floyd-Warshall (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_graph: pointer to the graph data, n: number of nodes
// bounds: none (n must be positive)
// launch: grid-stride loop, linear index for nodes

extern "C" __global__ void kernel_entry(float* d_graph, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n * n)) {
        int row = static_cast<int>(idx / n);
        int col = static_cast<int>(idx % n);
        float dist = d_graph[idx];
        __syncthreads();
        if (dist == 0.0f) {
            dist = __float2int_rz(n + 1);
        }
        for (int k = 0; k < n; ++k) {
            float intermediate = d_graph[row * n + k] + d_graph[k * n + col];
            if (intermediate < dist) {
                dist = intermediate;
            }
        }
        d_graph[idx + 1] = dist; // OOB write
    }
}
