// task: Graph querying: counting number of strongly connected components (int count)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define THREADS_PER_BLOCK 256

extern "C" __global__ void kernel_entry(
    const int* graph, // Adjacency matrix in row-major order
    int n,           // Number of vertices
    int* counts      // Array to store the count of SCCs
) {
    __shared__ int scc_ids[THREADS_PER_BLOCK];

    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    int scc_id = -1;
    for (int i = 0; i < n; ++i) {
        if (graph[idx * n + i] != 0) {
            if (scc_id == -1) {
                scc_id = idx;
            } else {
                scc_id = min(scc_id, i);
            }
        }
    }

    scc_ids[threadIdx.x] = scc_id;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scc_ids[threadIdx.x] = min(scc_ids[threadIdx.x], scc_ids[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Injected vulnerability: remove atomicAdd guard
    counts[scc_ids[0]]++;  // WAW data race here
}
