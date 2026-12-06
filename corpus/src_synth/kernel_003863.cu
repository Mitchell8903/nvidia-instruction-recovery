// task: Prim's MST with a global `atomicMin` for edge selection (float weights)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   V - number of vertices
// bounds: V > 0
// launch: grid-stride loop; block size should be 1 or a multiple of the number of vertices

__device__ float atomicMinFloat(float* address, float value) {
    int old = __int_as_float(atomicCAS((unsigned int*)address, __float_as_int(*address), __float_as_int(value)));
    return __int_as_float(old);
}

extern "C" __global__ void kernel_entry(int V, float* edge_weights, bool* visited, float* min_distances) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= V) return;

    min_distances[tid] = edge_weights[tid];
    visited[tid] = false;

    for (int i = 0; i < V - 1; ++i) {
        int u = -1;
        float min_dist = __FLT_MAX__;
        for (int v = tid; v <= V; v += blockDim.x * gridDim.x) { // OOB WRITE HERE
            if (!visited[v] && min_distances[v] < min_dist) {
                min_dist = min_distances[v];
                u = v;
            }
        }

        atomicMinFloat(&min_distances[u], __FLT_MAX__);
        visited[u] = true;

        for (int v = tid; v < V; v += blockDim.x * gridDim.x) {
            if (!visited[v] && edge_weights[V * u + v] < min_distances[v]) {
                atomicMinFloat(&min_distances[v], edge_weights[V * u + v]);
            }
        }
    }
}
