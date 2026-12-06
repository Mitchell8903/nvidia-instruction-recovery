// task: Bellman-Ford using CUDA dynamic parallelism to launch sub-kernels (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dist[] - input distances, pred[] - output predecessors, n - number of vertices, e - number of edges
// bounds: n > 0, e > 0
// launch: grid-stride loop over vertices

__device__ void relax(float* dist, int* pred, float* weights, int u, int v) {
    if (dist[u] != __FLT_MAX__ && dist[v] > dist[u] + weights[v]) {
        dist[v] = dist[u] + weights[v];
        pred[v] = u;
    }
}

extern "C" __global__ void kernel_entry(float* dist, int* pred, float* weights, int n, int e) {
    long long v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    for (int i = 0; i < n - 1; ++i) {
        // Removed __syncthreads() to introduce race
        if (threadIdx.x == 0) {
            // Launch sub-kernels to relax edges
            for (int j = blockIdx.y * blockDim.y + threadIdx.y; j < e; j += blockDim.y * gridDim.y) {
                int u, v;
                float weight;
                // Unpack edge data
                // Assuming a simple packed array of edge data: [u, v, weight]
                u = (int)(j / 3);
                v = (int)((j % 3) / 2);
                weight = weights[j];
                relax(dist, pred, &weight, u, v);
            }
        }
    }
}
