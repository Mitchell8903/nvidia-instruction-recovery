// task: Prim's MST using block-wide atomic operations for minimum edge (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>
#define THREADS_PER_BLOCK 128

extern "C" __global__ void kernel_entry(float* graph, int* edges, float* min_edges, char* visited, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int pid = tid + bid * blockDim.x;

    __shared__ float shared_min_edges[THREADS_PER_BLOCK];
    __shared__ int shared_edges[THREADS_PER_BLOCK];

    if (pid >= n) return;

    float my_min_edge = -1.0f;
    int my_edge = -1;
    visited[pid] = 0;

    for (int i = pid; i < n * n; i += gridDim.x * blockDim.x) {
        int row = i / n;
        int col = i % n;
        if (row == pid || col == pid) continue;
        if (visited[row]) continue;
        if (graph[i] < my_min_edge || my_min_edge == -1.0f) {
            my_min_edge = graph[i];
            my_edge = row * n + col;
        }
    }

    shared_min_edges[tid] = my_min_edge;
    shared_edges[tid] = my_edge;

    __syncthreads();

    if (tid % 2 == 0) { // Injected barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            if (shared_min_edges[tid + s] < shared_min_edges[tid] || 
                (shared_min_edges[tid + s] == shared_min_edges[tid] && shared_edges[tid + s] < shared_edges[tid])) {
                shared_min_edges[tid] = shared_min_edges[tid + s];
                shared_edges[tid] = shared_edges[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        min_edges[bid] = shared_min_edges[0];
        edges[bid * 2] = pid;
        edges[bid * 2 + 1] = shared_edges[0];
    }
}
