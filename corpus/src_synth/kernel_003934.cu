// task: Bellman-Ford for detecting negative cycles in a specific sub-path (bool)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n: number of vertices, m: number of edges, edgeList: pointer to an array of edges where each edge is represented as (src, dest, weight)
// bounds: 0 <= src < n, 0 <= dest < n, -1.7e308 <= weight <= 1.7e308
// launch: grid size (n/256 + 1), block size (256)

extern "C" __global__ void kernel_entry(int n, int m, const float *edgeList, bool *result) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i >= n / 256 + 1) return;

    __shared__ float dist[256];
    
    if (tid < n) {
        dist[tid] = tid == 0 ? 0 : 1.7e308;
    }
    // Removed __syncthreads() here

    for (int k = 0; k < n - 1; ++k) {
        if (i < n / 256 + 1) {
            int src = i * 256 + tid;
            for (int j = 0; j < m; ++j) {
                int edgeSrc = __ldg(edgeList + 3 * j);
                int edgeDest = __ldg(edgeList + 3 * j + 1);
                float weight = __ldg(edgeList + 3 * j + 2);

                if (src == edgeSrc && dist[edgeDest] > dist[src] + weight) {
                    dist[edgeDest] = dist[src] + weight;
                }
            }
        }
    }

    // Moved the read and write operation after the barrier
    __syncthreads();
    if (tid < n) {
        for (int j = 0; j < m; ++j) {
            int edgeSrc = __ldg(edgeList + 3 * j);
            int edgeDest = __ldg(edgeList + 3 * j + 1);
            float weight = __ldg(edgeList + 3 * j + 2);

            if (edgeSrc == tid && dist[edgeDest] > dist[tid] + weight) {
                result[tid] = true;
                return; // Early exit on negative cycle detection
            }
        }
    }
}
